import SwiftUI

/// The app's look, shared with the editor's web page: layered near-black
/// shades, and Keemography red kept for the one main action on a screen.
enum Theme {
    static let background = Color(red: 8 / 255, green: 8 / 255, blue: 10 / 255)
    static let card = Color(red: 19 / 255, green: 19 / 255, blue: 23 / 255)
    static let raised = Color(red: 33 / 255, green: 33 / 255, blue: 39 / 255)
    static let line = Color.white.opacity(0.06)
    static let brand = Color(red: 230 / 255, green: 57 / 255, blue: 57 / 255)
    static let softRed = Color(red: 1, green: 123 / 255, blue: 123 / 255)

    static func statusColor(_ status: String) -> Color {
        switch status {
        case "done": return .green
        case "planned": return .yellow
        case "error": return softRed
        default: return .cyan
        }
    }
}

/// The big red button that sits at the bottom of a screen, within thumb reach.
struct PrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.body.weight(.semibold))
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, minHeight: 54)
            .background(Theme.brand.opacity(isEnabled ? 1 : 0.35), in: .rect(cornerRadius: 16))
            .scaleEffect(configuration.isPressed ? 0.98 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}

/// Holds a screen's main button in a bar along the bottom edge.
struct BottomBar<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        VStack(spacing: 8) { content }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 8)
            .frame(maxWidth: .infinity)
            .background(.ultraThinMaterial)
            .overlay(alignment: .top) { Rectangle().fill(Theme.line).frame(height: 1) }
    }
}

/// A small colored dot and a word for where a video stands.
struct StatusPill: View {
    let status: String
    let text: String

    var body: some View {
        HStack(spacing: 6) {
            Circle().fill(Theme.statusColor(status)).frame(width: 7, height: 7)
            Text(text).font(.footnote.weight(.medium)).foregroundStyle(Theme.statusColor(status))
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 4)
        .background(Theme.statusColor(status).opacity(0.12), in: .capsule)
    }
}

/// A short error line in red with a warning sign.
struct ErrorLine: View {
    let text: String

    var body: some View {
        Label {
            Text(text).foregroundStyle(Theme.softRed)
        } icon: {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.softRed)
        }
        .font(.subheadline)
    }
}

extension View {
    /// Dark layered background for lists and forms.
    func themedList() -> some View {
        scrollContentBackground(.hidden)
            .background(Theme.background)
    }
}
