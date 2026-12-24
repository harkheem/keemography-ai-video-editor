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
    static let brandLight = Color(red: 1, green: 92 / 255, blue: 80 / 255)
    static let brandDeep = Color(red: 181 / 255, green: 40 / 255, blue: 40 / 255)

    /// Near-black with a soft red glow in the top corner, for depth.
    static var backdrop: some View {
        ZStack {
            background
            RadialGradient(colors: [brand.opacity(0.30), .clear], center: .topLeading,
                           startRadius: 0, endRadius: 460)
            RadialGradient(colors: [Color(red: 0.35, green: 0.2, blue: 0.9).opacity(0.10), .clear],
                           center: .topTrailing, startRadius: 0, endRadius: 360)
        }
        .ignoresSafeArea()
    }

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

    private var fill: AnyShapeStyle {
        isEnabled
            ? AnyShapeStyle(LinearGradient(colors: [Theme.brandLight, Theme.brand, Theme.brandDeep],
                                           startPoint: .top, endPoint: .bottom))
            : AnyShapeStyle(Theme.brand.opacity(0.35))
    }

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.body.weight(.bold))
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, minHeight: 56)
            .background(fill, in: .capsule)
            .overlay(Capsule().stroke(Color.white.opacity(0.18), lineWidth: 1))
            .shadow(color: Theme.brand.opacity(isEnabled ? 0.45 : 0), radius: 18, y: 8)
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
            .padding(.top, 28)
            .padding(.bottom, 8)
            .frame(maxWidth: .infinity)
            .background(
                LinearGradient(colors: [Theme.background.opacity(0), Theme.background.opacity(0.92), Theme.background],
                               startPoint: .top, endPoint: .bottom)
                    .ignoresSafeArea()
            )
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
            .background(Theme.backdrop)
    }
}
