import SwiftUI

struct VideosView: View {
    @EnvironmentObject private var store: Store
    @State private var creating = false
    @State private var deleting: Project?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    HomeHeader()
                    if store.projects.isEmpty {
                        EmptyHome()
                    } else {
                        LazyVStack(spacing: 18) {
                            ForEach(store.projects) { p in
                                VideoCard(project: p, onOpen: { if !p.isUploading { store.openJob = p.id } },
                                          onDelete: { deleting = p })
                            }
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)
                .padding(.bottom, 24)
            }
            .scrollIndicators(.hidden)
            .background(Theme.backdrop)
            .toolbar(.hidden, for: .navigationBar)
            .safeAreaInset(edge: .bottom) {
                BottomBar {
                    Button { creating = true } label: { Label("New video", systemImage: "plus") }
                        .buttonStyle(PrimaryButtonStyle())
                }
            }
            .refreshable { await store.refresh() }
            .task {
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(5))
                    if store.projects.contains(where: \.isWorking) { await store.refresh() }
                }
            }
        }
        .sheet(isPresented: $creating) { NewVideoView() }
        .fullScreenCover(item: Binding(get: { store.openJob.map(OpenJob.init) },
                                       set: { store.openJob = $0?.id })) { ReviewView(job: $0.id) }
        .confirmationDialog("Delete this video?", isPresented: Binding(get: { deleting != nil },
                                                                       set: { if !$0 { deleting = nil } }),
                            titleVisibility: .visible, presenting: deleting) { p in
            Button("Delete", role: .destructive) { Task { await store.delete(p.id) } }
        } message: { _ in
            Text("It's removed from your Mac and this list. Anything saved to Photos stays.")
        }
        .alert(store.notice ?? "", isPresented: Binding(get: { store.notice != nil && store.openJob == nil },
                                                        set: { if !$0 { store.notice = nil } })) {}
    }
}

struct OpenJob: Identifiable { let id: String }

// MARK: Header

/// Keemography wordmark, settings, and a count of where your videos stand.
private struct HomeHeader: View {
    @EnvironmentObject private var store: Store

    private var ready: Int { store.projects.filter { $0.status == "done" }.count }
    private var toReview: Int { store.projects.filter { $0.status == "planned" }.count }
    private var working: Int { store.projects.filter(\.isWorking).count }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 12) {
                Image(systemName: "play.fill")
                    .font(.system(size: 18, weight: .bold))
                    .foregroundStyle(.white)
                    .frame(width: 44, height: 44)
                    .background(
                        LinearGradient(colors: [Theme.brandLight, Theme.brandDeep],
                                       startPoint: .topLeading, endPoint: .bottomTrailing),
                        in: .rect(cornerRadius: 13)
                    )
                    .shadow(color: Theme.brand.opacity(0.5), radius: 12, y: 4)
                VStack(alignment: .leading, spacing: 2) {
                    Text("KEEMOGRAPHY")
                        .font(.system(size: 21, weight: .black).width(.expanded))
                        .foregroundStyle(.white)
                    Text("AI video editor")
                        .font(.footnote.weight(.medium))
                        .foregroundStyle(.white.opacity(0.55))
                }
                Spacer()
                Menu {
                    Button("Change Mac address", systemImage: "desktopcomputer") { store.disconnect() }
                } label: {
                    Image(systemName: "gearshape.fill")
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.8))
                        .frame(width: 44, height: 44)
                        .background(Color.white.opacity(0.08), in: .circle)
                }
                .accessibilityLabel("Settings")
            }

            if !store.projects.isEmpty {
                HStack(spacing: 10) {
                    CountTile(number: store.projects.count, label: store.projects.count == 1 ? "video" : "videos",
                              color: .white)
                    CountTile(number: ready, label: "ready", color: .green)
                    if toReview > 0 {
                        CountTile(number: toReview, label: "to review", color: .yellow)
                    } else {
                        CountTile(number: working, label: "in progress", color: .cyan)
                    }
                }
            }
        }
        .padding(.top, 8)
    }
}

private struct CountTile: View {
    let number: Int
    let label: String
    let color: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("\(number)")
                .font(.system(size: 26, weight: .bold, design: .rounded))
                .foregroundStyle(color)
                .monospacedDigit()
            Text(label)
                .font(.caption.weight(.medium))
                .foregroundStyle(.white.opacity(0.55))
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(Color.white.opacity(0.05), in: .rect(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(Theme.line))
    }
}

// MARK: Video card

/// One video, shown big: a still from its opening shot, its name over it,
/// and a strip of the next shots underneath.
private struct VideoCard: View {
    @EnvironmentObject private var store: Store
    let project: Project
    let onOpen: () -> Void
    let onDelete: () -> Void

    @State private var plan: API.PlanSummary?
    @State private var poster: UIImage?
    @State private var strip: [UIImage] = []

    private var tint: Color { Theme.statusColor(project.status) }
    private var hasPlan: Bool { ["planned", "done", "error"].contains(project.status) }

    private var uploaded: Double {
        project.bytes == 0 ? 0 : Double(store.sentBytes(project)) / Double(project.bytes)
    }

    private var fraction: Double {
        project.isUploading ? uploaded : Double(min(100, max(0, project.progress))) / 100
    }

    private var statusText: String {
        project.isUploading && project.bytes > 0
            ? "Uploading \(uploaded.formatted(.percent.precision(.fractionLength(0))))" : project.statusText
    }

    private var details: String {
        var parts: [String] = []
        if let plan, !plan.plan.isEmpty {
            parts.append("\(plan.plan.count) clips")
            let seconds = plan.plan.reduce(0) { $0 + ($1.seconds ?? 0) }
            if seconds > 0 { parts.append("\(Int(seconds.rounded()))s") }
        }
        parts.append(project.createdAt.formatted(.relative(presentation: .named)))
        return parts.joined(separator: "  ·  ")
    }

    var body: some View {
        Button(action: onOpen) {
            VStack(alignment: .leading, spacing: 0) {
                ZStack(alignment: .bottomLeading) {
                    artwork
                        .frame(height: 214)
                        .frame(maxWidth: .infinity)
                        .clipped()
                    LinearGradient(colors: [.clear, .black.opacity(0.25), .black.opacity(0.9)],
                                   startPoint: .top, endPoint: .bottom)
                    if project.status == "done" {
                        Image(systemName: "play.fill")
                            .font(.system(size: 22, weight: .bold))
                            .foregroundStyle(.white)
                            .frame(width: 60, height: 60)
                            .background(.ultraThinMaterial, in: .circle)
                            .overlay(Circle().stroke(Color.white.opacity(0.25)))
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        StatusPill(status: project.status, text: statusText)
                        Text(project.title.isEmpty ? "Untitled video" : project.title)
                            .font(.title3.weight(.bold))
                            .foregroundStyle(.white)
                            .lineLimit(2)
                            .multilineTextAlignment(.leading)
                    }
                    .padding(16)
                }
                .frame(height: 214)

                VStack(alignment: .leading, spacing: 12) {
                    if !strip.isEmpty {
                        HStack(spacing: 3) {
                            ForEach(strip.indices, id: \.self) { i in
                                Image(uiImage: strip[i])
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 42)
                                    .clipped()
                            }
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                    HStack {
                        Text(details)
                            .font(.footnote.weight(.medium))
                            .foregroundStyle(.white.opacity(0.6))
                            .lineLimit(1)
                        Spacer(minLength: 8)
                        if !project.isUploading {
                            Text(project.status == "planned" ? "Review" : project.status == "done" ? "Watch" : "Open")
                                .font(.footnote.weight(.semibold))
                                .foregroundStyle(project.status == "planned" ? Color.black : Color.white)
                                .padding(.horizontal, 14)
                                .frame(minHeight: 32)
                                .background(project.status == "planned" ? Color.yellow : Color.white.opacity(0.1),
                                            in: .capsule)
                        }
                    }
                    if project.isWorking {
                        VStack(alignment: .leading, spacing: 6) {
                            ProgressView(value: fraction).tint(tint)
                            Text(project.isUploading
                                 ? "You can lock your phone. Don't swipe the app closed until this finishes."
                                 : "Your Mac is working on it. You can close the app.")
                                .font(.caption).foregroundStyle(.white.opacity(0.55))
                        }
                    }
                    if project.status == "error", let error = project.error {
                        ErrorLine(text: error)
                    }
                }
                .padding(14)
            }
            .background(Theme.card)
            .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 24, style: .continuous).stroke(Color.white.opacity(0.08)))
            .shadow(color: tint.opacity(project.status == "done" || project.status == "planned" ? 0.18 : 0.08),
                    radius: 24, y: 10)
        }
        .buttonStyle(CardPressStyle())
        .overlay(alignment: .topTrailing) {
            Menu {
                if !project.isUploading {
                    Button("Open", systemImage: "arrow.up.right") { onOpen() }
                }
                Button("Delete", systemImage: "trash", role: .destructive) { onDelete() }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 15, weight: .bold))
                    .foregroundStyle(.white)
                    .frame(width: 36, height: 36)
                    .background(.ultraThinMaterial, in: .circle)
            }
            .padding(12)
            .accessibilityLabel("More")
        }
        .contextMenu {
            Button("Delete", systemImage: "trash", role: .destructive) { onDelete() }
        }
        .task(id: project.status) { await loadStills() }
    }

    /// The opening shot's still, or a colored stand-in while there isn't one yet.
    @ViewBuilder private var artwork: some View {
        if let poster {
            Image(uiImage: poster)
                .resizable()
                .aspectRatio(contentMode: .fill)
        } else {
            ZStack {
                LinearGradient(colors: [tint.opacity(0.45), Theme.brand.opacity(0.25), Theme.raised],
                               startPoint: .topLeading, endPoint: .bottomTrailing)
                Image(systemName: placeholderIcon)
                    .font(.system(size: 64, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.14))
                    .offset(x: 70, y: -20)
            }
        }
    }

    private var placeholderIcon: String {
        switch project.status {
        case "uploading": return "arrow.up.circle"
        case "error": return "exclamationmark.triangle"
        default: return "wand.and.stars"
        }
    }

    @MainActor
    private func loadStills() async {
        guard hasPlan, let api = store.api,
              let summary = await Stills.shared.plan(for: project.id, status: project.status, api: api),
              let first = summary.plan.first else { return }
        plan = summary
        poster = await Stills.shared.image(api.thumbURL(project.id, first.id))
        var frames: [UIImage] = []
        for item in summary.plan.dropFirst().prefix(5) {
            if let image = await Stills.shared.image(api.thumbURL(project.id, item.id)) { frames.append(image) }
        }
        strip = frames
    }
}

private struct CardPressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.98 : 1)
            .animation(.easeOut(duration: 0.15), value: configuration.isPressed)
    }
}

// MARK: Empty state

private struct EmptyHome: View {
    var body: some View {
        VStack(spacing: 26) {
            ZStack {
                stackedCard(colors: [Color(red: 0.95, green: 0.55, blue: 0.2), Theme.brandDeep])
                    .rotationEffect(.degrees(-10))
                    .offset(x: -54, y: 10)
                stackedCard(colors: [Color(red: 0.45, green: 0.3, blue: 0.95), Color(red: 0.15, green: 0.1, blue: 0.35)])
                    .rotationEffect(.degrees(9))
                    .offset(x: 54, y: 12)
                stackedCard(colors: [Theme.brandLight, Theme.brandDeep])
                    .overlay {
                        Image(systemName: "play.fill")
                            .font(.system(size: 30, weight: .bold))
                            .foregroundStyle(.white)
                    }
                    .shadow(color: Theme.brand.opacity(0.55), radius: 28, y: 12)
            }
            .frame(height: 190)
            .padding(.top, 30)

            VStack(spacing: 10) {
                Text("Your first video starts here")
                    .font(.title2.weight(.bold))
                    .foregroundStyle(.white)
                Text("Pick clips from your phone, tell the editor the story, and your Mac cuts it together.")
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.6))
                    .multilineTextAlignment(.center)
            }
            .padding(.horizontal, 12)

            VStack(alignment: .leading, spacing: 14) {
                Step(number: 1, text: "Choose clips from Photos or Files")
                Step(number: 2, text: "Say what the video is about")
                Step(number: 3, text: "Review the storyboard, then save to Photos")
            }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.white.opacity(0.05), in: .rect(cornerRadius: 20))
            .overlay(RoundedRectangle(cornerRadius: 20).stroke(Theme.line))
        }
        .frame(maxWidth: .infinity)
    }

    private func stackedCard(colors: [Color]) -> some View {
        RoundedRectangle(cornerRadius: 20, style: .continuous)
            .fill(LinearGradient(colors: colors, startPoint: .topLeading, endPoint: .bottomTrailing))
            .frame(width: 128, height: 168)
            .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).stroke(Color.white.opacity(0.2)))
    }

    private struct Step: View {
        let number: Int
        let text: String

        var body: some View {
            HStack(spacing: 12) {
                Text("\(number)")
                    .font(.subheadline.weight(.bold))
                    .foregroundStyle(.white)
                    .frame(width: 28, height: 28)
                    .background(Theme.brand.opacity(0.85), in: .circle)
                Text(text)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(.white.opacity(0.85))
            }
        }
    }
}
