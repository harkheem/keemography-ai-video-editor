import CoreTransferable
import Foundation
import UniformTypeIdentifiers

/// Where clips wait on the phone until they've been sent.
enum Files {
    static let partSize = 32 * 1024 * 1024

    static let root: URL = {
        var dir = URL.applicationSupportDirectory.appending(path: "Editor", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? dir.setResourceValues(values)
        return dir
    }()

    static var outbox: URL { root.appending(path: "outbox", directoryHint: .isDirectory) }
    static var inbox: URL { root.appending(path: "inbox", directoryHint: .isDirectory) }
    static var projects: URL { root.appending(path: "projects.json") }

    static func folder(_ upload: String) -> URL {
        outbox.appending(path: upload, directoryHint: .isDirectory)
    }

    static func part(_ upload: String, _ index: Int) -> URL {
        folder(upload).appending(path: "\(index).part")
    }

    static func remove(_ url: URL) { try? FileManager.default.removeItem(at: url) }

    /// Copies a picked file into the app, keeping its name.
    static func importCopy(of source: URL) throws -> URL {
        let dir = inbox.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let copy = dir.appending(path: source.lastPathComponent)
        try FileManager.default.copyItem(at: source, to: copy)
        return copy
    }

    /// Cuts a file into parts so a dropped connection only repeats one of them.
    /// Works from the end and shortens the file as it goes, so a clip never takes
    /// up its own size twice.
    static func split(_ source: URL) throws -> Upload {
        let size = Int64(try source.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0)
        guard size > 0 else { throw AppError("\(source.lastPathComponent) is empty.") }
        let upload = Upload(id: UUID().uuidString.lowercased(), filename: source.lastPathComponent,
                            size: size, partSize: partSize)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: source.path)
        let file = try FileHandle(forUpdating: source)
        defer { try? file.close() }
        do {
            try FileManager.default.createDirectory(at: folder(upload.id), withIntermediateDirectories: true)
            for index in (0..<upload.total).reversed() {
                try Task.checkCancellation()
                try autoreleasepool {
                    let start = UInt64(index) * UInt64(partSize)
                    try file.seek(toOffset: start)
                    let data = try file.read(upToCount: partSize) ?? Data()
                    guard Int64(data.count) == upload.length(of: index) else {
                        throw AppError("\(upload.filename) couldn't be read fully.")
                    }
                    // Readable while the phone is locked, which is when it gets sent.
                    try data.write(to: part(upload.id, index),
                                   options: .completeFileProtectionUntilFirstUserAuthentication)
                    try file.truncate(atOffset: start)
                }
            }
        } catch {
            remove(folder(upload.id))
            throw error
        }
        return upload
    }

    // MARK: Space

    /// Left free on top of the clips, so the phone doesn't fill up completely.
    static let spareSpace: Int64 = 500_000_000

    static var freeSpace: Int64 {
        let values = try? root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    static func size(of file: URL) -> Int64 {
        let allowed = file.startAccessingSecurityScopedResource()
        defer { if allowed { file.stopAccessingSecurityScopedResource() } }
        return Int64((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
    }

    static func isOutOfSpace(_ error: Error) -> Bool {
        var next: NSError? = error as NSError
        while let e = next {
            if e.domain == NSCocoaErrorDomain && e.code == NSFileWriteOutOfSpaceError { return true }
            if e.domain == NSPOSIXErrorDomain && e.code == Int(ENOSPC) { return true }
            next = e.userInfo[NSUnderlyingErrorKey] as? NSError
        }
        return false
    }

    static func text(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: max(0, bytes), countStyle: .file)
    }
}

/// A video handed over by the photo picker, in its original quality.
struct PickedVideo: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: .movie) { received in
            PickedVideo(url: try Files.importCopy(of: received.file))
        }
    }
}
