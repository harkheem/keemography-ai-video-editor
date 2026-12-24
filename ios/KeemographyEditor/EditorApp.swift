import SwiftUI
import UserNotifications

@main
struct EditorApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @StateObject private var store = Store.shared
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            Group {
                if store.server == nil { ConnectView() } else { VideosView() }
            }
            .environmentObject(store)
            .preferredColorScheme(.dark)
            .tint(Theme.brand)
        }
        .onChange(of: phase) { _, new in
            switch new {
            case .active:
                Task { await store.refresh() }
            case .background:
                // A render may have just been started from the storyboard page.
                let app = UIApplication.shared
                var token = UIBackgroundTaskIdentifier.invalid
                token = app.beginBackgroundTask { app.endBackgroundTask(token) }
                Task {
                    await store.refresh()
                    app.endBackgroundTask(token)
                }
            default:
                break
            }
        }
    }
}

final class AppDelegate: NSObject, UIApplicationDelegate, UNUserNotificationCenterDelegate {
    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions options: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        UNUserNotificationCenter.current().delegate = self
        Store.shared.resumeTransfers()
        return true
    }

    func application(_ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
                     completionHandler: @escaping () -> Void) {
        Store.shared.backgroundDone[identifier] = completionHandler
    }

    func userNotificationCenter(_ center: UNUserNotificationCenter,
                                willPresent notification: UNNotification) async -> UNNotificationPresentationOptions {
        [.banner, .sound]
    }

    func userNotificationCenter(_ center: UNUserNotificationCenter,
                                didReceive response: UNNotificationResponse) async {
        let job = response.notification.request.content.userInfo["job"] as? String
        await MainActor.run { Store.shared.openJob = job }
    }
}
