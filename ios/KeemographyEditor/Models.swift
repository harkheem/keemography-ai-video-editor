import Foundation

/// One file on its way to the editor, cut into numbered parts.
struct Upload: Codable, Identifiable, Hashable {
    let id: String
    let filename: String
    let size: Int64
    let partSize: Int
    var sent: Set<Int> = []

    var total: Int { Int((size + Int64(partSize) - 1) / Int64(partSize)) }
    var isComplete: Bool { sent.count >= total }

    func length(of part: Int) -> Int64 {
        min(Int64(partSize), size - Int64(part) * Int64(partSize))
    }

    var sentBytes: Int64 { sent.reduce(0) { $0 + length(of: $1) } }
}

struct VideoSettings: Codable, Hashable {
    var story = ""
    var tone = "Cinematic"
    var seconds = 45
    var aspect = "auto"
    var storyboard = true
    var keepOriginalAudio = false
    var openingTitle = true
    var aiTitle = true
    var title = ""
    var engine = ""       // mac | gpt; empty until the Mac says which it suggests
    var aiReview = false
    var useMobileData = false

    static let tones = ["Cinematic", "Energetic", "Sentimental", "Epic", "Calm"]
    static let aspects = ["auto", "9:16", "16:9", "1:1", "4:5"]
}

struct Project: Codable, Identifiable, Hashable {
    let id: String
    var title: String
    var createdAt: Date
    var uploads: [Upload] = []
    var useMobileData = false
    var status = "uploading"
    var progress = 0
    var message = ""
    var error: String?

    var bytes: Int64 { uploads.reduce(0) { $0 + $1.size } }
    var sentBytes: Int64 { uploads.reduce(0) { $0 + $1.sentBytes } }
    var isUploading: Bool { status == "uploading" }
    var isWorking: Bool { ["uploading", "pending", "running"].contains(status) }

    var statusText: String {
        switch status {
        case "uploading": return "Uploading \(bytes == 0 ? 0 : Int(sentBytes * 100 / bytes))%"
        case "pending": return "Starting"
        case "running": return "Editing \(progress)%"
        case "planned": return "Storyboard ready to review"
        case "done": return "Ready"
        case "error": return "Needs attention"
        default: return status.capitalized
        }
    }
}

/// What the editor reports about a video.
struct ServerJob: Decodable {
    let job_id: String
    let status: String
    let progress: Int
    let message: String
    let error: String?
    let title: String
    let created_at: Double?
}

/// Which AI can edit right now: the free one on the Mac, or paid GPT.
struct Engines: Decodable {
    struct Mac: Decodable { let ready: Bool; let problem: String? }
    let `default`: String
    let mac: Mac
}

struct AppError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
