import SwiftUI

struct ConnectView: View {
    @EnvironmentObject private var store: Store
    @State private var address = ""
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        Form {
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
            Section {
                Button(action: connect) {
                    HStack {
                        Text("Connect")
                        if busy { Spacer(); ProgressView() }
                    }
                }
                .disabled(busy || address.isEmpty)
            } footer: {
                if let error { Text(error).foregroundStyle(.red) }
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
