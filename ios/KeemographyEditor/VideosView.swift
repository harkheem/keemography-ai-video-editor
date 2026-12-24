import SwiftUI

struct VideosView: View {
    @EnvironmentObject private var store: Store
    @State private var creating = false
    @State private var deleting: Project?

    var body: some View {
        NavigationStack {
            List {
                ForEach(store.projects) { p in
                    Button { if !p.isUploading { store.openJob = p.id } } label: { VideoRow(project: p) }
                        .listRowBackground(Theme.card)
                        .listRowSeparator(.hidden)
                        .swipeActions {
                            Button("Delete", role: .destructive) { deleting = p }
                        }
                }
            }
            .listStyle(.insetGrouped)
            .listRowSpacing(10)
            .themedList()
            .overlay {
                if store.projects.isEmpty {
                    ContentUnavailableView("No videos yet", systemImage: "film.stack",
                                           description: Text("Tap New video to pick your clips."))
                }
            }
            .navigationTitle("Videos")
            .toolbarBackground(Theme.background, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Menu {
                        Button("Change Mac address") { store.disconnect() }
                    } label: { Label("Settings", systemImage: "gearshape") }
                }
            }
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

private struct VideoRow: View {
    @EnvironmentObject private var store: Store
    let project: Project

    private var uploaded: Double {
        project.bytes == 0 ? 0 : Double(store.sentBytes(project)) / Double(project.bytes)
    }

    private var statusText: String {
        project.isUploading && project.bytes > 0
            ? "Uploading \(uploaded.formatted(.percent.precision(.fractionLength(0))))" : project.statusText
    }

    private var tint: Color { Theme.statusColor(project.status) }

    private var icon: String {
        switch project.status {
        case "uploading": return "arrow.up"
        case "planned": return "rectangle.stack"
        case "done": return "play.fill"
        case "error": return "exclamationmark"
        default: return "wand.and.stars"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 12) {
                Image(systemName: icon)
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(tint)
                    .frame(width: 40, height: 40)
                    .background(tint.opacity(0.12), in: .rect(cornerRadius: 12))
                VStack(alignment: .leading, spacing: 6) {
                    Text(project.title).font(.headline).lineLimit(2).foregroundStyle(.primary)
                    HStack(spacing: 8) {
                        StatusPill(status: project.status, text: statusText)
                        Text(project.createdAt.formatted(.relative(presentation: .named)))
                            .font(.footnote).foregroundStyle(.secondary).lineLimit(1)
                    }
                }
                Spacer(minLength: 0)
                if !project.isUploading {
                    Image(systemName: "chevron.right")
                        .font(.footnote.weight(.semibold))
                        .foregroundStyle(.tertiary)
                        .padding(.top, 12)
                }
            }
            if project.isWorking {
                ProgressView(value: project.isUploading ? uploaded : Double(min(100, max(0, project.progress))) / 100)
                    .tint(tint)
                Text(project.isUploading ? "You can lock your phone. Don't swipe the app closed until this finishes."
                     : "Your Mac is working on it. You can close the app.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if project.status == "error", let error = project.error {
                ErrorLine(text: error)
            }
        }
        .padding(.vertical, 6)
    }
}
