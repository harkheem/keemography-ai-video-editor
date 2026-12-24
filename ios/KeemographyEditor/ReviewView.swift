import SwiftUI
import WebKit

/// The editor's own page for the storyboard and the finished video.
struct ReviewView: View {
    @EnvironmentObject private var store: Store
    @Environment(\.dismiss) private var dismiss
    let job: String

    var body: some View {
        NavigationStack {
            Group {
                if let api = store.api { EditorPage(api: api, job: job) }
            }
            .ignoresSafeArea(edges: .bottom)
            .background(Theme.background)
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(Theme.background, for: .navigationBar)
            .toolbarBackground(.visible, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                if store.saving.contains(job) {
                    ToolbarItem(placement: .primaryAction) {
                        HStack(spacing: 8) { ProgressView(); Text("Saving to Photos").font(.subheadline) }
                    }
                }
            }
            .alert(store.notice ?? "", isPresented: Binding(get: { store.notice != nil },
                                                            set: { if !$0 { store.notice = nil } })) {}
        }
        .onDisappear { Task { await store.refresh() } }
    }
}

private struct EditorPage: UIViewRepresentable {
    let api: API
    let job: String

    func makeCoordinator() -> Coordinator { Coordinator(host: api.base.host()) }

    func makeUIView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.allowsInlineMediaPlayback = true
        // Shows the page as this phone, so it can open this phone's videos.
        let source = "localStorage.setItem('keemo_session_id', '\(api.session)')"
        config.userContentController.addUserScript(
            WKUserScript(source: source, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        config.userContentController.add(context.coordinator, name: "keemo")
        let view = WKWebView(frame: .zero, configuration: config)
        view.navigationDelegate = context.coordinator
        view.isOpaque = false
        view.backgroundColor = UIColor(red: 8 / 255, green: 8 / 255, blue: 10 / 255, alpha: 1)
        view.scrollView.backgroundColor = view.backgroundColor
        var page = URLComponents(url: api.base, resolvingAgainstBaseURL: false)!
        page.path = "/"
        page.queryItems = [URLQueryItem(name: "job", value: job)]
        view.load(URLRequest(url: page.url!))
        return view
    }

    func updateUIView(_ view: WKWebView, context: Context) {}

    static func dismantleUIView(_ view: WKWebView, coordinator: Coordinator) {
        view.configuration.userContentController.removeScriptMessageHandler(forName: "keemo")
    }

    @MainActor
    final class Coordinator: NSObject, WKScriptMessageHandler, WKNavigationDelegate {
        let host: String?
        init(host: String?) { self.host = host }

        func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
            guard message.frameInfo.securityOrigin.host == host,
                  let body = message.body as? [String: Any] else { return }
            switch body["type"] as? String {
            case "save":
                if let id = body["jobId"] as? String { Task { await Store.shared.saveToPhotos(id) } }
            case "close":
                Store.shared.openJob = nil
            default:
                break
            }
        }

        func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                     decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void) {
            let own = action.request.url?.host() == host || action.request.url?.scheme == "blob"
            decisionHandler(own ? .allow : .cancel)
        }

        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                     withError error: Error) {
            Store.shared.notice = "Can't reach your Mac. Check that the editor is running and Tailscale is connected."
        }
    }
}
