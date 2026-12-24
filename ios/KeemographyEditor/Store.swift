import Foundation
import Photos
import SwiftUI
import UserNotifications

/// Keeps the list of videos and hands transfers to iOS, which carries on with
/// them while the app is closed or the phone is locked.
@MainActor
final class Store: NSObject, ObservableObject {
    static let shared = Store()
    // Kept apart because iOS only wakes the app once every transfer in a group is
    // finished: uploads must not be held up by the request that waits for the video.
    static let uploadsID = "com.keemography.editor.transfers"
    static let resultsID = "com.keemography.editor.results"

    @Published private(set) var projects: [Project] = []
    @Published var openJob: String?
    @Published var notice: String?
    @Published private(set) var saving: Set<String> = []
    @Published private(set) var server: URL?

    /// Given by iOS when it wakes the app to deliver finished transfers.
    var backgroundDone: [String: () -> Void] = [:]

    private var refreshing = false
    private var inFlight: [String: Int64] = [:]     // bytes of parts being sent right now

    private lazy var uploads = makeSession(Self.uploadsID)
    private lazy var results = makeSession(Self.resultsID)

    private func makeSession(_ id: String) -> URLSession {
        let c = URLSessionConfiguration.background(withIdentifier: id)
        c.isDiscretionary = false
        c.sessionSendsLaunchEvents = true
        c.httpMaximumConnectionsPerHost = 4
        c.timeoutIntervalForRequest = 120
        c.timeoutIntervalForResource = 3 * 24 * 3600
        return URLSession(configuration: c, delegate: self, delegateQueue: .main)
    }

    private func allTasks() async -> [URLSessionTask] {
        await uploads.allTasks + results.allTasks
    }

    var api: API? { server.map { API(base: $0, session: API.sessionID) } }

    override init() {
        super.init()
        server = UserDefaults.standard.string(forKey: "server").flatMap(URL.init(string:))
        if let data = try? Data(contentsOf: Files.projects),
           let saved = try? JSONDecoder().decode([Project].self, from: data) {
            projects = saved
        }
        cleanUp()
    }

    // MARK: Connection

    func connect(to text: String) async throws {
        guard let url = API.address(from: text) else {
            throw AppError("That doesn't look right. It should end in .ts.net")
        }
        _ = try await API(base: url, session: API.sessionID).jobs()
        UserDefaults.standard.set(url.absoluteString, forKey: "server")
        server = url
        await refresh()
    }

    func disconnect() {
        UserDefaults.standard.removeObject(forKey: "server")
        server = nil
    }

    // MARK: Creating a video

    /// Registers the video with the Mac, then queues every part with iOS.
    func start(_ settings: VideoSettings, clips: [Upload], music: Upload?) async throws {
        guard let api else { throw AppError("Connect to your Mac first.") }
        let uploads = clips + (music.map { [$0] } ?? [])
        for u in uploads { _ = try await api.register(u) }
        var p = Project(id: UUID().uuidString.lowercased(), title: settings.story, createdAt: .now)
        p.uploads = uploads
        p.useMobileData = settings.useMobileData
        try await api.createProject(id: p.id, settings: settings, clips: clips.map(\.id), music: music?.id)
        projects.removeAll { $0.id == p.id }     // a refresh may have listed it already
        projects.insert(p, at: 0)
        save()
        for u in uploads {
            for i in 0..<u.total { sendPart(project: p, upload: u, index: i) }
        }
        waitForResult(p.id)
        _ = try? await UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound])
    }

    func delete(_ id: String) async {
        let gone = projects.first { $0.id == id }
        for task in await allTasks() where task.taskDescription?.contains(id) == true { task.cancel() }
        projects.removeAll { $0.id == id }
        gone?.uploads.forEach { Files.remove(Files.folder($0.id)) }
        save()
        try? await api?.delete(id)
    }

    // MARK: Keeping up to date

    func refresh() async {
        guard let api, !refreshing else { return }
        refreshing = true
        defer { refreshing = false }
        // Videos this new may be missing from an answer that was already on its way.
        let justCreated = Date.now - 120
        guard let jobs = try? await api.jobs() else {
            await requeueMissing(online: false)
            return
        }
        let known = Dictionary(jobs.map { ($0.job_id, $0) }, uniquingKeysWith: { a, _ in a })
        for i in projects.indices.reversed() {
            guard let job = known[projects[i].id] else {
                if projects[i].createdAt > justCreated { continue }
                // The Mac clears old videos after a while.
                projects[i].uploads.forEach { Files.remove(Files.folder($0.id)) }
                projects.remove(at: i)
                continue
            }
            apply(job, at: i)
        }
        for job in jobs where !projects.contains(where: { $0.id == job.job_id }) {
            projects.append(Project(id: job.job_id, title: job.title,
                                    createdAt: Date(timeIntervalSince1970: job.created_at ?? 0)))
            apply(job, at: projects.count - 1)
        }
        projects.sort { $0.createdAt > $1.createdAt }
        save()
        await requeueMissing(online: true)
    }

    private func apply(_ job: ServerJob, at i: Int) {
        // A local failure to send clips stays visible until the video is deleted.
        if projects[i].status == "error", job.status == "uploading" { return }
        let wasUploading = projects[i].isUploading && !projects[i].uploads.isEmpty
        projects[i].status = job.status
        projects[i].progress = job.progress
        projects[i].message = job.message
        projects[i].error = job.error
        projects[i].title = job.title
        if job.status != "uploading" {
            projects[i].uploads.forEach { Files.remove(Files.folder($0.id)) }
        }
        if wasUploading, ["pending", "running"].contains(job.status) { alert(job.job_id, "uploaded") }
    }

    /// Makes sure nothing was forgotten, for example after the app was swiped away.
    private func requeueMissing(online: Bool) async {
        guard let api else { return }
        // Taken before asking iOS, so a video queued in between isn't queued twice.
        let working = projects.filter(\.isWorking)
        let queued = Set(await allTasks().compactMap(\.taskDescription))
        for p in working {
            if !queued.contains("wait/\(p.id)") { waitForResult(p.id) }
            guard p.isUploading else { continue }
            for u in p.uploads {
                func missing() -> [Int] {
                    guard let now = upload(p.id, u.id) else { return [] }     // deleted meanwhile
                    return (0..<u.total).filter { !now.sent.contains($0) && !queued.contains(partName(p.id, u.id, $0)) }
                }
                if missing().isEmpty { continue }
                if online, let state = try? await api.uploadState(u.id) { markSent(p.id, u.id, Set(state.received)) }
                for i in missing() { sendPart(project: p, upload: u, index: i) }
            }
        }
    }

    // MARK: Transfers

    private func partName(_ project: String, _ upload: String, _ index: Int) -> String {
        "part/\(project)/\(upload)/\(index)"
    }

    private func sendPart(project p: Project, upload u: Upload, index: Int, after delay: TimeInterval = 0) {
        guard let api else { return }
        let file = Files.part(u.id, index)
        guard FileManager.default.fileExists(atPath: file.path) else {
            fail(p.id, "A clip is missing from this phone. Delete this video and start it again.")
            return
        }
        var r = URLRequest(url: api.url("/api/uploads/\(u.id)/parts/\(index)"))
        r.httpMethod = "PUT"
        r.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        r.allowsCellularAccess = p.useMobileData
        r.allowsExpensiveNetworkAccess = p.useMobileData
        let task = uploads.uploadTask(with: r, fromFile: file)
        task.taskDescription = partName(p.id, u.id, index)
        task.countOfBytesClientExpectsToSend = u.length(of: index)
        task.countOfBytesClientExpectsToReceive = 4096
        if delay > 0 { task.earliestBeginDate = .now + delay }
        task.resume()
    }

    /// Leaves a request with iOS that the Mac only answers once the video needs you.
    private func waitForResult(_ id: String, after delay: TimeInterval = 0) {
        guard let api else { return }
        let task = results.downloadTask(with: api.url("/api/wait/\(id)"))
        task.taskDescription = "wait/\(id)"
        if delay > 0 { task.earliestBeginDate = .now + delay }
        task.resume()
    }

    func saveToPhotos(_ id: String) async {
        guard let api, !saving.contains(id) else { return }
        guard await PHPhotoLibrary.requestAuthorization(for: .addOnly) == .authorized else {
            notice = "Allow Keemo Editor to add to Photos in the Settings app, then try again."
            return
        }
        saving.insert(id)
        let task = results.downloadTask(with: api.url("/api/download/\(id)"))
        task.taskDescription = "save/\(id)"
        task.resume()
    }

    private func finishedPart(_ ids: [String], status: Int, error: Error?) {
        guard ids.count == 4, let index = Int(ids[3]) else { return }
        let (pid, uid) = (ids[1], ids[2])
        inFlight[ids.joined(separator: "/")] = nil
        guard let p = projects.first(where: { $0.id == pid }), let u = upload(pid, uid) else { return }
        if (error as? URLError)?.code == .cancelled { return }     // picked up again by refresh
        if error == nil, (200..<300).contains(status) {
            markSent(pid, uid, [index])
        } else if error == nil, [400, 404, 413].contains(status) {
            fail(pid, "Your Mac no longer has this upload. Delete this video and start it again.")
        } else {
            sendPart(project: p, upload: u, index: index, after: 60)
        }
    }

    private func markSent(_ pid: String, _ uid: String, _ parts: Set<Int>) {
        guard let i = projects.firstIndex(where: { $0.id == pid }),
              let j = projects[i].uploads.firstIndex(where: { $0.id == uid }) else { return }
        for n in parts.subtracting(projects[i].uploads[j].sent) { Files.remove(Files.part(uid, n)) }
        projects[i].uploads[j].sent.formUnion(parts)
        if projects[i].isUploading, projects[i].uploads.allSatisfy(\.isComplete) {
            projects[i].status = "pending"
            alert(pid, "uploaded")
        }
        save()
    }

    private func upload(_ pid: String, _ uid: String) -> Upload? {
        projects.first { $0.id == pid }?.uploads.first { $0.id == uid }
    }

    private func fail(_ id: String, _ message: String) {
        guard let i = projects.firstIndex(where: { $0.id == id }), projects[i].status != "error" else { return }
        projects[i].status = "error"
        projects[i].error = message
        save()
        alert(id, "error")
    }

    private func finishedWaiting(_ id: String, _ reply: URL) {
        struct Reply: Decodable { let status: String }
        guard let data = try? Data(contentsOf: reply),
              let status = try? JSONDecoder().decode(Reply.self, from: data).status,
              let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].status = status
        save()
        alert(id, status)
    }

    /// Bytes sent so far, counting parts that are partly through.
    func sentBytes(_ p: Project) -> Int64 {
        min(p.bytes, p.sentBytes + inFlight.filter { $0.key.hasPrefix("part/\(p.id)/") }.values.reduce(0, +))
    }

    // MARK: Alerts, storage

    private func alert(_ id: String, _ status: String) {
        let c = UNMutableNotificationContent()
        switch status {
        case "uploaded": (c.title, c.body) = ("Clips uploaded", "Your Mac is working on the video now. You can close the app.")
        case "planned": (c.title, c.body) = ("Storyboard ready", "Tap to review it and start the render.")
        case "done": (c.title, c.body) = ("Your video is ready", "Tap to watch and save it.")
        default: (c.title, c.body) = ("Your video needs attention", "Tap to see what happened.")
        }
        c.sound = .default
        c.userInfo = ["job": id]
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: id, content: c, trigger: nil))
    }

    private func save() {
        guard let data = try? JSONEncoder().encode(projects) else { return }
        try? data.write(to: Files.projects, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }

    /// Clears clips left behind by a video that was never started.
    private func cleanUp() {
        Files.remove(Files.inbox)
        let wanted = Set(projects.flatMap(\.uploads).map(\.id))
        for name in (try? FileManager.default.contentsOfDirectory(atPath: Files.outbox.path)) ?? []
        where !wanted.contains(name) {
            Files.remove(Files.folder(name))
        }
    }

    /// Reconnects to transfers iOS was handling while the app was closed.
    func resumeTransfers() { _ = (uploads, results) }
}

// Every callback below arrives on the main queue (see delegateQueue).
extension Store: URLSessionDownloadDelegate, URLSessionTaskDelegate {
    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64,
                                totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        let name = task.taskDescription ?? ""
        MainActor.assumeIsolated {
            inFlight[name] = totalBytesSent
            objectWillChange.send()
        }
    }

    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let ids = (task.taskDescription ?? "").components(separatedBy: "/")
        let status = (task.response as? HTTPURLResponse)?.statusCode ?? 0
        MainActor.assumeIsolated {
            switch ids.first {
            case "part":
                finishedPart(ids, status: status, error: error)
            case "wait" where ids.count == 2:
                let cancelled = (error as? URLError)?.code == .cancelled
                let working = projects.first { $0.id == ids[1] }?.isWorking ?? false
                if working, !cancelled, status != 404 { waitForResult(ids[1], after: 60) }
            case "save" where ids.count == 2 && (error != nil || status != 200):
                saving.remove(ids[1])
                notice = "The video didn't download. Please try again."
            default:
                break
            }
        }
    }

    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                                didFinishDownloadingTo location: URL) {
        let ids = (downloadTask.taskDescription ?? "").components(separatedBy: "/")
        guard ids.count == 2, (downloadTask.response as? HTTPURLResponse)?.statusCode == 200 else { return }
        if ids[0] == "wait" {
            MainActor.assumeIsolated { finishedWaiting(ids[1], location) }
        } else if ids[0] == "save" {
            // iOS deletes `location` when this returns, so keep our own copy first.
            let movie = FileManager.default.temporaryDirectory.appending(path: "keemography_\(ids[1].prefix(8)).mp4")
            Files.remove(movie)
            let moved = (try? FileManager.default.moveItem(at: location, to: movie)) != nil
            Task { @MainActor in
                var saved = false
                if moved {
                    saved = (try? await PHPhotoLibrary.shared().performChanges {
                        PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: movie)
                    }) != nil
                    Files.remove(movie)
                }
                self.saving.remove(ids[1])
                self.notice = saved ? "Saved to Photos." : "The video couldn't be saved to Photos."
            }
        }
    }

    nonisolated func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        let id = session.configuration.identifier ?? ""
        MainActor.assumeIsolated { backgroundDone.removeValue(forKey: id)?() }
    }
}
