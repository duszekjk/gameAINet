import AppKit
import Carbon
import SwiftUI
import UniformTypeIdentifiers

struct PlayView: View {
    @ObservedObject var player: PlayController
    @ObservedObject var trainer: TrainingController
    @ObservedObject var projects: ProjectStore
    @State private var projectID = ""
    @State private var hotkey: GlobalHotkey?
    @State private var hotkeyError: String?

    var body: some View {
        Form {
            Section("Project and model") {
                Picker("Project", selection: $projectID) {
                    Text("Current training configuration").tag("")
                    ForEach(projects.projects) { project in
                        Text(project.name).tag(project.id)
                    }
                }
                HStack {
                    Text(player.checkpoint.isEmpty ? "No checkpoint selected" : player.checkpoint)
                        .lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Button("Best") { chooseCheckpoint("best.pt") }
                    Button("Latest") { chooseCheckpoint("latest.pt") }
                    Button("Browse…") {
                        let panel = NSOpenPanel()
                        panel.allowedContentTypes = [UTType(filenameExtension: "pt") ?? .data]
                        panel.canChooseDirectories = false
                        if panel.runModal() == .OK, let url = panel.url {
                            player.checkpoint = url.path
                        }
                    }
                }
                Text("Uses the trained checkpoint directly, including its vocabulary, mouse mode and recurrent state.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Game window") {
                Picker("Window", selection: $player.selectedTargetID) {
                    Text("Choose a window").tag("")
                    ForEach(player.targets) { target in
                        Text(target.name).tag(target.id)
                    }
                }
                Button("Refresh game windows") { Task { await player.refresh() } }
                Text("Only the selected window is captured. Keyboard and mouse events are system-level; keep the game focused.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Control") {
                Text(player.status)
                Text("Predictions: \(player.predictions)")
                if player.running {
                    Button("Stop and release all inputs") { Task { await player.stop() } }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                } else {
                    Button("Start AI control") { Task { await player.start() } }
                        .buttonStyle(.borderedProminent)
                }
                Text("Emergency stop: Control + Option + Command + Escape. Each new prediction cancels all remaining scheduled actions. Keys and buttons already held remain pressed until released or playback stops.")
                    .font(.caption).foregroundStyle(.secondary)
                if let hotkeyError { Text(hotkeyError).foregroundStyle(.red) }
            }
        }
        .formStyle(.grouped)
        .onAppear {
            player.python = trainer.python
            if player.checkpoint.isEmpty { chooseCheckpoint("best.pt") }
            Task { await player.refresh() }
            if hotkey == nil {
                let shortcut = GlobalHotkey(keyCode: UInt32(kVK_Escape),
                                           modifiers: UInt32(controlKey | optionKey | cmdKey),
                                           identifier: 2) {
                    Task { @MainActor in await player.stop() }
                }
                do { try shortcut.start(); hotkey = shortcut }
                catch { hotkeyError = error.localizedDescription }
            }
        }
        .onChange(of: projectID) { _ in
            chooseCheckpoint("best.pt")
        }
        .onChange(of: trainer.output) { _ in
            if projectID.isEmpty { chooseCheckpoint("best.pt") }
        }
    }

    private func chooseCheckpoint(_ name: String) {
        let folder = projectID.isEmpty ? trainer.output :
            (UserDefaults.standard.string(forKey: "GameAINet.projectOutput." + projectID) ?? trainer.output)
        guard !folder.isEmpty else { return }
        let candidate = URL(fileURLWithPath: folder).appendingPathComponent(name).path
        if FileManager.default.fileExists(atPath: candidate) {
            player.checkpoint = candidate
        } else {
            player.checkpoint = candidate
        }
    }
}
