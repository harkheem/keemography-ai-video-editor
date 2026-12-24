import SwiftUI
import UIKit

/// Still frames from each video's storyboard, kept in memory so the home
/// screen doesn't flicker or ask the Mac again every few seconds.
@MainActor
final class Stills {
    static let shared = Stills()

    private var plans: [String: API.PlanSummary] = [:]
    private var images: [URL: UIImage] = [:]

    /// The storyboard for a video. Kept per status, since a re-render can change it.
    func plan(for job: String, status: String, api: API) async -> API.PlanSummary? {
        let key = job + ":" + status
        if let saved = plans[key] { return saved }
        guard let summary = try? await api.planSummary(job) else { return nil }
        plans[key] = summary
        return summary
    }

    func image(_ url: URL) async -> UIImage? {
        if let saved = images[url] { return saved }
        var request = URLRequest(url: url)
        request.timeoutInterval = 30
        guard let reply = try? await URLSession.shared.data(for: request),
              (reply.1 as? HTTPURLResponse)?.statusCode == 200,
              let image = UIImage(data: reply.0) else { return nil }
        images[url] = image
        return image
    }
}
