import Photos
import PhotosUI
import SwiftUI

struct NewVideoView: View {
    @EnvironmentObject private var store: Store
    @Environment(\.dismiss) private var dismiss

    @State private var settings = VideoSettings()
    @State private var picked: [PhotosPickerItem] = []
    @State private var files: [URL] = []            // videos chosen in the Files app
    @State private var music: URL?
    @State private var choosingFiles = false
    @State private var choosingMusic = false
    @State private var work: Task<Void, Never>?
    @State private var step = ""
    @State private var error: String?
    @State private var photosSize: Int64?           // nil until known, or if Photos access is off
    @State private var freeSpace = Files.freeSpace
    @State private var engines: Engines?

    /// Space the phone needs for everything chosen, once all the sizes are known.
    private var needed: Int64? {
        guard clipCount > 0, picked.isEmpty || photosSize != nil else { return nil }
        let chosen = files + (music.map { [$0] } ?? [])
        return (picked.isEmpty ? 0 : photosSize ?? 0) + chosen.reduce(0) { $0 + Files.size(of: $1) }
    }
    private var missing: Int64 { max(0, (needed ?? 0) + Files.spareSpace - freeSpace) }
    private var tooBig: Bool { needed != nil && missing > 0 }

    private var clipCount: Int { picked.count + files.count }
    private var story: String { settings.story.trimmingCharacters(in: .whitespacesAndNewlines) }

    private var needsTitle: Bool {
        settings.openingTitle && !settings.aiTitle
            && settings.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var macProblem: String? { settings.engine == "mac" ? engines?.mac.problem : nil }

    @ViewBuilder private var engineNote: some View {
        if let macProblem {
            Text(macProblem).foregroundStyle(Theme.softRed)
        } else if settings.engine == "gpt" {
            Text("About \((Double(clipCount) * 0.1 + 0.1).formatted(.currency(code: "USD"))) for this video. Stills from your clips are sent to OpenAI.")
        } else {
            Text("Slower. Your clips are not sent to any AI company.")
        }
    }

    private func checkEngines() async {
        guard let found = try? await store.api?.engines() else { return }
        engines = found
        if settings.engine.isEmpty { settings.engine = found.default }
    }

    private var canStart: Bool { clipCount > 0 && !story.isEmpty && !needsTitle && macProblem == nil && work == nil && !tooBig }

    private var startTitle: String {
        switch clipCount {
        case 0: return "Start editing"
        case 1: return "Start editing 1 clip"
        default: return "Start editing \(clipCount) clips"
        }
    }

    private var secondsBinding: Binding<Double> {
        Binding(get: { Double(settings.seconds) }, set: { settings.seconds = Int($0.rounded()) })
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    PhotosPicker(selection: $picked, maxSelectionCount: 300, matching: .videos,
                                 preferredItemEncoding: .current, photoLibrary: .shared()) {
                        LabeledContent {
                            Text(picked.isEmpty ? "Choose" : "\(picked.count)")
                        } label: {
                            Label("From Photos", systemImage: "photo.on.rectangle")
                        }
                    }
                    Button { choosingFiles = true } label: {
                        LabeledContent {
                            Text(files.isEmpty ? "Choose" : "\(files.count)")
                        } label: {
                            Label("From Files", systemImage: "folder")
                        }
                    }
                    .fileImporter(isPresented: $choosingFiles, allowedContentTypes: [.movie],
                                  allowsMultipleSelection: true) { result in
                        if case .success(let urls) = result { files = urls }
                    }
                } header: { Text("Clips") } footer: { spaceNote }
                    .listRowBackground(Theme.card)

                Section {
                    TextField("A golden-hour photoshoot, raw and emotional", text: $settings.story, axis: .vertical)
                        .lineLimit(3...6)
                } header: { Text("Story") } footer: { Text("The editor uses this to pick and order your clips.") }
                    .listRowBackground(Theme.card)

                Section {
                    Picker("Which AI edits this video", selection: $settings.engine) {
                        Text("My Mac (free)").tag("mac")
                        Text("GPT (paid)").tag("gpt")
                    }
                    .pickerStyle(.segmented)
                } header: { Text("Which AI edits this video?") } footer: { engineNote }
                    .listRowBackground(Theme.card)

                Section("Style") {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Tone").font(.subheadline).foregroundStyle(.secondary)
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                ForEach(VideoSettings.tones, id: \.self) { tone in
                                    ToneChip(title: tone, selected: settings.tone == tone) { settings.tone = tone }
                                }
                            }
                        }
                    }
                    .padding(.vertical, 4)

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Length").font(.subheadline).foregroundStyle(.secondary)
                            Spacer()
                            Text("\(settings.seconds) seconds").font(.subheadline.weight(.semibold)).monospacedDigit()
                        }
                        Slider(value: secondsBinding, in: 15...180, step: 5)
                    }
                    .padding(.vertical, 4)

                    VStack(alignment: .leading, spacing: 10) {
                        Text("Shape").font(.subheadline).foregroundStyle(.secondary)
                        Picker("Shape", selection: $settings.aspect) {
                            ForEach(VideoSettings.aspects, id: \.self) { Text($0 == "auto" ? "Auto" : $0).tag($0) }
                        }
                        .pickerStyle(.segmented)
                    }
                    .padding(.vertical, 4)

                }
                .listRowBackground(Theme.card)

                Section {
                    Toggle("Opening title", isOn: $settings.openingTitle)
                    if settings.openingTitle {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("Do you want AI to come up with a title for this video?")
                            Picker("Who writes the title", selection: $settings.aiTitle) {
                                Text("Yes").tag(true)
                                Text("No, I'll write it").tag(false)
                            }
                            .pickerStyle(.segmented)
                        }
                        .padding(.vertical, 4)
                        if !settings.aiTitle {
                            TextField("Your title", text: $settings.title)
                                .onChange(of: settings.title) { _, new in
                                    if new.count > 60 { settings.title = String(new.prefix(60)) }
                                }
                        }
                    }
                } header: { Text("Title") } footer: {
                    if settings.openingTitle && settings.aiTitle {
                        Text("Based on your story and what's in your clips. You can edit it or get a new one later.")
                    }
                }
                .listRowBackground(Theme.card)

                Section("Sound") {
                    Button { choosingMusic = true } label: {
                        LabeledContent {
                            Text(music?.lastPathComponent ?? "None").lineLimit(1)
                        } label: {
                            Label("Music", systemImage: "music.note")
                        }
                    }
                    .fileImporter(isPresented: $choosingMusic, allowedContentTypes: [.audio]) { result in
                        if case .success(let url) = result { music = url }
                    }
                    if music != nil { Button("Remove music", role: .destructive) { music = nil } }
                    Toggle("Keep the clips' own sound", isOn: $settings.keepOriginalAudio)
                }
                .listRowBackground(Theme.card)

                Section {
                    Toggle("Let me review the storyboard first", isOn: $settings.storyboard)
                    Toggle("Extra AI review", isOn: $settings.aiReview)
                    Toggle("Upload on mobile data", isOn: $settings.useMobileData)
                } footer: {
                    Text(settings.storyboard
                         ? "Your Mac stops for your OK before it makes the final video."
                         : "Your Mac goes straight to the finished video.")
                }
                .listRowBackground(Theme.card)

                if let error {
                    Section { ErrorLine(text: error) }
                        .listRowBackground(Theme.card)
                }
            }
            .themedList()
            .disabled(work != nil)
            .navigationTitle("New video")
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(Theme.background, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { work?.cancel(); dismiss() }
                }
            }
            .safeAreaInset(edge: .bottom) {
                BottomBar {
                    if clipCount == 0 || story.isEmpty || needsTitle {
                        Text(clipCount == 0 ? "Pick some clips to start"
                             : story.isEmpty ? "Add a story to start" : "Type a title, or let AI write it")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    Button(action: start) {
                        Label(startTitle, systemImage: "wand.and.stars")
                    }
                    .buttonStyle(PrimaryButtonStyle())
                    .disabled(!canStart)
                }
            }
            .overlay {
                if work != nil {
                    VStack(spacing: 14) {
                        ProgressView().controlSize(.large).tint(Theme.brand)
                        Text(step).font(.headline)
                        Text("Keep the app open for this part. After it, you can lock your phone.")
                            .font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    }
                    .padding(24)
                    .frame(maxWidth: .infinity)
                    .background(Theme.raised, in: .rect(cornerRadius: 20))
                    .overlay(RoundedRectangle(cornerRadius: 20).stroke(Theme.line))
                    .padding(32)
                }
            }
        }
        .interactiveDismissDisabled(work != nil)
        .task(id: settings.engine) { await checkEngines() }
        .task(id: picked) {
            photosSize = nil
            freeSpace = Files.freeSpace
            if !picked.isEmpty { photosSize = await sizeInPhotos(picked.map(\.itemIdentifier)) }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in
            freeSpace = Files.freeSpace      // you may have just cleared some
        }
    }

    @ViewBuilder private var spaceNote: some View {
        if let needed {
            if tooBig {
                Text("These need \(Files.text(needed + Files.spareSpace)) of free space and your phone has \(Files.text(freeSpace)). Free up \(Files.text(missing)) more, or pick fewer clips.")
                    .foregroundStyle(Theme.softRed)
            } else {
                Text("These clips take \(Files.text(needed)) while they upload. Your phone has \(Files.text(freeSpace)) free. The space comes back as they're sent.")
            }
        } else if clipCount > 0 {
            Text("Your phone has \(Files.text(freeSpace)) free. To see how much your clips need, allow access to Photos in the Settings app.")
        }
    }

    /// Total size of the picked videos. The picker itself doesn't tell, so this needs Photos access.
    private func sizeInPhotos(_ ids: [String?]) async -> Int64? {
        let status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        guard status == .authorized || status == .limited else { return nil }
        let wanted = ids.compactMap { $0 }
        return await Task.detached {
            let found = PHAsset.fetchAssets(withLocalIdentifiers: wanted, options: nil)
            guard found.count == ids.count else { return nil }      // some are outside limited access
            var total: Int64 = 0
            found.enumerateObjects { asset, _, _ in
                let videos = PHAssetResource.assetResources(for: asset)
                    .filter { [.video, .fullSizeVideo].contains($0.type) }
                total += videos.map { ($0.value(forKey: "fileSize") as? Int64) ?? 0 }.max() ?? 0
            }
            return total > 0 ? total : nil
        }.value
    }

    private func start() {
        error = nil
        step = "Checking your Mac"
        var chosen = settings
        chosen.story = story
        work = Task {
            UIApplication.shared.isIdleTimerDisabled = true
            var ready: [Upload] = []
            do {
                _ = try await store.api?.jobs()
                for (n, item) in picked.enumerated() {
                    step = "Preparing clip \(n + 1) of \(clipCount)"
                    guard let video = try await item.loadTransferable(type: PickedVideo.self) else {
                        throw AppError("One of the clips couldn't be opened.")
                    }
                    ready.append(try await prepare(video.url))
                }
                for (n, file) in files.enumerated() {
                    step = "Preparing clip \(picked.count + n + 1) of \(clipCount)"
                    ready.append(try await prepare(copied(file)))
                }
                var song: Upload?
                if let music {
                    step = "Preparing music"
                    song = try await prepare(copied(music))
                    ready.append(song!)
                }
                try Task.checkCancellation()
                step = "Starting upload"
                try await store.start(chosen, clips: song == nil ? ready : Array(ready.dropLast()), music: song)
                dismiss()
            } catch {
                ready.forEach { Files.remove(Files.folder($0.id)) }
                freeSpace = Files.freeSpace
                if Files.isOutOfSpace(error) {
                    let done = ready.reduce(0) { $0 + $1.size }
                    self.error = "Your phone ran out of space after \(ready.count) of \(clipCount) clips (\(Files.text(done))). It has \(Files.text(freeSpace)) free now. "
                        + (tooBig ? "Free up \(Files.text(missing)) more, or pick fewer clips." : "Free up some space or pick fewer clips.")
                } else if !(error is CancellationError) {
                    self.error = error.localizedDescription
                }
            }
            UIApplication.shared.isIdleTimerDisabled = false
            work = nil
        }
    }

    private func copied(_ url: URL) throws -> URL {
        let allowed = url.startAccessingSecurityScopedResource()
        defer { if allowed { url.stopAccessingSecurityScopedResource() } }
        return try Files.importCopy(of: url)
    }

    /// Splits off the main thread, then removes the temporary copy.
    private func prepare(_ url: URL) async throws -> Upload {
        let splitting = Task.detached(priority: .userInitiated) {
            defer { Files.remove(url.deletingLastPathComponent()) }
            return try Files.split(url)
        }
        return try await withTaskCancellationHandler { try await splitting.value } onCancel: { splitting.cancel() }
    }
}

/// One tone choice: filled white when picked, like the editor's web page.
private struct ToneChip: View {
    let title: String
    let selected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(title)
                .font(.subheadline.weight(.medium))
                .padding(.horizontal, 14)
                .frame(minHeight: 36)
                .foregroundStyle(selected ? Color.black : Color.secondary)
                .background(selected ? Color.white : Theme.raised, in: .capsule)
        }
        .buttonStyle(.plain)
    }
}
