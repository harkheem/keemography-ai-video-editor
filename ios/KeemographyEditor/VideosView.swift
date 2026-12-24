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
                        .swipeActions {
                            Button("Delete", role: .destructive) { deleting = p }
                        }
                }
            }
            .overlay {
                if store.projects.isEmpty {
                    ContentUnavailableView("No videos yet", systemImage: "film.stack",
                                           description: Text("Tap + to pick your clips."))
                }
            }
            .navigationTitle("Videos")
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Menu {
                        Button("Change Mac address") { store.disconnect() }
                    } label: { Label("Settings", systemImage: "gearshape") }
                }
                ToolbarItem(placement: .primaryAction) {
                    Button { creating = true } label: { Label("New video", systemImage: "plus") }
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

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(project.title).font(.headline).lineLimit(2).foregroundStyle(.primary)
            Text(project.isUploading && project.bytes > 0
                 ? "Uploading \(uploaded.formatted(.percent.precision(.fractionLength(0))))" : project.statusText)
                .font(.subheadline)
                .foregroundStyle(project.status == "done" ? .green : project.status == "error" ? .red : .secondary)
            if project.isWorking {
                ProgressView(value: project.isUploading ? uploaded : Double(min(100, max(0, project.progress))) / 100)
                Text(project.isUploading ? "You can lock your phone. Don't swipe the app closed until this finishes."
                     : "Your Mac is working on it. You can close the app.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if project.status == "error", let error = project.error {
                Text(error).font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 4)
    }
}
