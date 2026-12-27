import Foundation

/// Talks to the editor running on the Mac.
struct API {
    let base: URL
    let session: String

    static let sessionID: String = {
        let key = "sessionID"
        if let saved = UserDefaults.standard.string(forKey: key) { return saved }
        let new = UUID().uuidString.lowercased()
        UserDefaults.standard.set(new, forKey: key)
        return new
    }()

    /// Accepts "mac-studio.example.ts.net" or a full https address.
    static func address(from text: String) -> URL? {
        var t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.isEmpty { return nil }
        if !t.contains("://") { t = "https://" + t }
        guard let parts = URLComponents(string: t), parts.scheme == "https",
              let host = parts.host, host.contains(".") else { return nil }
        var clean = URLComponents()
        clean.scheme = "https"
        clean.host = host
        clean.port = parts.port
        return clean.url
    }

    func url(_ path: String, query: [String: String] = [:]) -> URL {
        var c = URLComponents(url: base, resolvingAgainstBaseURL: false)!
        c.path = path
        var items = [URLQueryItem(name: "session_id", value: session)]
        items += query.map { URLQueryItem(name: $0.key, value: $0.value) }
        c.queryItems = items
        return c.url!
    }

    func jobs() async throws -> [ServerJob] {
        struct Reply: Decodable { let jobs: [ServerJob] }
        return try await send(URLRequest(url: url("/api/jobs")), as: Reply.self).jobs
    }

    struct UploadState: Decodable { let received: [Int] }

    func register(_ upload: Upload) async throws -> UploadState {
        try await post("/api/uploads", [
            "upload_id": upload.id, "filename": upload.filename, "size": upload.size,
            "part_size": upload.partSize, "session_id": session,
        ], as: UploadState.self)
    }

    func uploadState(_ id: String) async throws -> UploadState {
        try await send(URLRequest(url: url("/api/uploads/\(id)")), as: UploadState.self)
    }

    func createProject(id: String, settings s: VideoSettings, clips: [String], music: String?) async throws {
        var body: [String: Any] = [
            "project_id": id, "session_id": session, "storyline": s.story, "tone": s.tone,
            "target_duration_sec": s.seconds, "aspect": s.aspect, "storyboard": s.storyboard,
            "review_pass": s.aiReview, "mix_original_audio": s.keepOriginalAudio,
            "show_opening_card": s.openingTitle, "upload_ids": clips,
            "title_text": s.openingTitle && !s.aiTitle ? s.title : "",
            "engine": s.engine,
        ]
        if let music { body["music_upload_id"] = music }
        struct Reply: Decodable { let job_id: String }
        _ = try await post("/api/projects", body, as: Reply.self)
    }

    func engines() async throws -> Engines {
        try await send(URLRequest(url: url("/api/engines")), as: Engines.self)
    }

    func delete(_ id: String) async throws {
        var r = URLRequest(url: url("/api/job/\(id)"))
        r.httpMethod = "DELETE"
        struct Reply: Decodable { let deleted: String }
        _ = try await send(r, as: Reply.self)
    }

    /// The clips in a video's storyboard, in order. Used for the stills on the home screen.
    struct PlanItem: Decodable { let id: String; let seconds: Double? }
    struct PlanSummary: Decodable { let plan: [PlanItem] }

    func planSummary(_ job: String) async throws -> PlanSummary {
        try await send(URLRequest(url: url("/api/plan/\(job)")), as: PlanSummary.self)
    }

    /// A still frame of one storyboard clip.
    func thumbURL(_ job: String, _ ref: String) -> URL {
        url("/api/thumb/\(job)/\(ref)")
    }

    // MARK: Requests

    private struct Problem: Decodable { let detail: String }

    private func post<T: Decodable>(_ path: String, _ body: [String: Any], as type: T.Type) async throws -> T {
        var r = URLRequest(url: url(path))
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try JSONSerialization.data(withJSONObject: body)
        return try await send(r, as: type)
    }

    private func send<T: Decodable>(_ request: URLRequest, as type: T.Type) async throws -> T {
        var request = request
        request.timeoutInterval = 20
        let data: Data, response: URLResponse
        do {
            (data, response) = try await URLSession.shared.data(for: request)
        } catch {
            throw AppError("Can't reach your Mac. Check that the editor is running and Tailscale is connected on this phone.")
        }
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else {
            if (502...504).contains(code) {
                throw AppError("Your Mac is on, but the editor isn't running. Open Start Video Editor on the Mac.")
            }
            throw AppError((try? JSONDecoder().decode(Problem.self, from: data).detail) ?? "The editor answered with an error (\(code)).")
        }
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw AppError("The editor on your Mac needs updating to work with this app.")
        }
    }
}
