import SwiftUI

struct ConnectView: View {
    @EnvironmentObject private var store: Store
    @State private var address = ""
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        Form {
            Section {
                VStack(spacing: 10) {
                    Image(systemName: "play.fill")
                        .font(.system(size: 22, weight: .bold))
                        .foregroundStyle(.white)
                        .frame(width: 56, height: 56)
                        .background(Theme.brand, in: .rect(cornerRadius: 16))
                    Text("Keemography").font(.title2.weight(.bold))
                    Text("Connect to the video editor on your Mac.")
                        .font(.subheadline).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
            }
            .listRowBackground(Color.clear)

            Section {
                TextField("your-mac.example.ts.net", text: $address)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                    .onSubmit(connect)
            } header: {
                Text("Your Mac's address")
            } footer: {
                Text("It's shown in the Start Video Editor window on your Mac, next to \"On your phone\". Tailscale needs to be connected on this phone.")
            }
            .listRowBackground(Theme.card)

            if let error {
                Section { ErrorLine(text: error) }
                    .listRowBackground(Theme.card)
            }
        }
        .themedList()
        .safeAreaInset(edge: .bottom) {
            BottomBar {
                Button(action: connect) {
                    HStack(spacing: 10) {
                        if busy { ProgressView().tint(.white) }
                        Text(busy ? "Connecting" : "Connect")
                    }
                }
                .buttonStyle(PrimaryButtonStyle())
                .disabled(busy || address.isEmpty)
            }
        }
    }

    private func connect() {
        guard !busy else { return }
        busy = true
        error = nil
        Task {
            do { try await store.connect(to: address) } catch { self.error = error.localizedDescription }
            busy = false
        }
    }
}
