import AppKit
import SwiftUI
import Charts

struct RecorderView: View {
    @ObservedObject var recorder: Recorder
    @ObservedObject var projects: ProjectStore
    @State private var destination: URL = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("GameAINet", isDirectory: true)


    private var selectedProjectID: String { projects.selectedProjectID }
    @State private var restoringProject = false
    @State private var hotkey: GlobalHotkey?
    @State private var hotkeyError: String?

    var body: some View {
        Form {
            if recorder.isRecording || recorder.isWaiting {
                Section("Recording status") {
                    HStack {
                        Text(recorder.status)
                            .font(.headline)
                        Spacer()
                        if recorder.isWaiting {
                            Button("Cancel waiting") { recorder.cancelWaiting() }
                        } else {
                            Button("Stop recording") { Task { await recorder.stop() } }
                        }
                    }
                    recordingDashboard
                }
            } else {
            Section("Recent projects") {
                Picker("Project", selection: $projects.selectedProjectID) {
                    Text("New / current selection").tag("")
                    ForEach(projects.projects) { project in
                        Text(project.name).tag(project.id)
                    }
                }
                Text("Window recordings are grouped by application. Each project remembers its capture settings and destination.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Capture source") {
                Picker("Area", selection: $recorder.configuration.area) {
                    ForEach(CaptureArea.allCases) { Text($0.rawValue).tag($0) }
                }
                Picker("Source", selection: $recorder.selectedTargetID) {
                    Text("Choose a source").tag("")
                    ForEach(recorder.availableTargets) { Text($0.name).tag($0.id) }
                }
                if let target = recorder.availableTargets.first(where: { $0.id == recorder.selectedTargetID }) {
                    Text("Selected source: " + target.name)
                        .font(.caption).foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                if !selectedProjectID.isEmpty,
                   let project = projects.project(id: selectedProjectID),
                   project.configuration.area == .window,
                   !recorder.availableTargets.contains(where: { projectID(for: $0) == selectedProjectID }) {
                    Label("Waiting for \(project.name) window — no other source will be selected.",
                          systemImage: "hourglass")
                        .foregroundStyle(.secondary)
                }
                HStack {
                    Button("Refresh sources") { Task { await recorder.refreshTargets() } }
                    Spacer()
                    Text("Choose the game window or display before recording.")
                        .foregroundStyle(.secondary)
                }
                if recorder.configuration.area == .center {
                    HStack {
                        Text("Center width/height")
                        Slider(value: $recorder.configuration.centerFraction, in: 0.1...1, step: 0.05)
                        Text("\(Int(recorder.configuration.centerFraction * 100))%")
                            .monospacedDigit()
                    }
                }
            }

            Section("Screenshots") {
                Picker("Resolution", selection: $recorder.configuration.outputSize) {
                    ForEach(OutputSize.allCases) { Text($0.rawValue).tag($0) }
                }
                if recorder.configuration.outputSize == .custom {
                    Picker("Preset resolution", selection: $recorder.configuration.resolutionPreset) {
                        Section("AI training") {
                            ForEach(ResolutionPreset.ai) { preset in
                                Text("AI · " + preset.rawValue).tag(preset)
                            }
                        }
                        Section("Games") {
                            ForEach(ResolutionPreset.games) { preset in
                                Text("Game · " + preset.rawValue).tag(preset)
                            }
                        }
                    }
                }
                Picker("Frames per second", selection: $recorder.configuration.framesPerSecond) {
                    ForEach(RecorderConfiguration.frameRateOptions, id: \.self) { rate in
                        Text(rate.formatted(.number.precision(.fractionLength(0...1))) + " FPS").tag(rate)
                    }
                }
                Picker("Image format", selection: $recorder.configuration.imageEncoding) {
                    ForEach(ImageEncoding.allCases) { Text($0.rawValue).tag($0) }
                }
                if recorder.configuration.imageEncoding == .jpeg {
                    HStack {
                        Text("JPEG quality")
                        Slider(value: $recorder.configuration.jpegQuality, in: 0.3...1)
                        Text("\(Int(recorder.configuration.jpegQuality * 100))%")
                    }
                }
            }

            Section("Game audio") {
                Toggle("Record low-quality game audio", isOn: $recorder.configuration.captureGameAudio)
                Text("System/game audio only, no microphone. Saved as 16 kHz mono AAC at 24 kbps for detecting sound events.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section("Timestamped events") {
                Toggle("Keyboard key down/up", isOn: $recorder.configuration.captureKeyboard)
                Toggle("Mouse button down/up and dragging", isOn: $recorder.configuration.captureMouseButtons)
                Toggle("Mouse movement", isOn: $recorder.configuration.captureMouseMovement)
                Toggle("Scrolling", isOn: $recorder.configuration.captureScroll)
                Text("Events are recorded independently of screenshot frequency. Physical keycodes are stored, not typed characters.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section("Global recording shortcut") {
                HStack {
                    Text("Toggle recording")
                    Spacer()
                    Text("§   ±")
                        .font(.system(size: 22, weight: .semibold, design: .rounded))
                        .frame(width: 82, height: 54)
                        .background(.quaternary, in: RoundedRectangle(cornerRadius: 10))
                        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.secondary.opacity(0.35)))
                }
                Text("Press the § / ± key below Escape and above Tab to start or stop recording, even when the game is focused. This key is reserved for recording control.")
                    .font(.caption).foregroundStyle(.secondary)
                if let hotkeyError {
                    Text(hotkeyError).foregroundStyle(.red)
                }
            }

            Section("Recording location") {
                HStack {
                    Text(destination.path).lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Button("Choose…") { chooseDestination() }
                }
            }

            Section {
                HStack {
                    if recorder.isWaiting {
                        Button("Cancel waiting") { recorder.cancelWaiting() }
                    } else if recorder.isRecording {
                        Button("Stop recording") { Task { await recorder.stop() } }
                            .keyboardShortcut(".", modifiers: [.command])
                    } else {
                        Button("Start recording") {
                            Task {
                                saveCurrentProject()
                                await recorder.start(destination: destination)
                            }
                        }
                        .keyboardShortcut("r", modifiers: [.command])
                        .disabled(recorder.availableTargets.isEmpty)
                    }
                    Spacer()
                    Text(recorder.status)
                        .foregroundStyle(recorder.isRecording ? .red : .secondary)
                }
                if let path = recorder.lastSessionURL {
                    HStack {
                        Text("Last session: \(path.lastPathComponent)").lineLimit(1)
                        Spacer()
                        Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([path]) }
                    }
                }
                if let error = recorder.errorText {
                    Text(error).foregroundStyle(.red).textSelection(.enabled)
                }
            }
            Section("Last recording") {
                recordingDashboard
            }
            if !recorder.isRecording, let session = recorder.lastSessionURL {
                Section("Recorded input distribution") {
                    InputFrequencyChart(directory: session)
                }
            }
            }
        }
        .formStyle(.grouped)
        .padding(12)
        .disabled(recorder.isRecording && recorder.status == "Stopping…")
        .task {
            await recorder.refreshTargets()
            while !Task.isCancelled {
                recorder.refreshStatistics()
                if !recorder.isRecording && !recorder.isWaiting &&
                   !selectedProjectID.isEmpty &&
                   recorder.configuration.area == .window &&
                   !recorder.availableTargets.contains(where: { projectID(for: $0) == selectedProjectID }) {
                    await recorder.refreshTargets()
                    if let target = recorder.availableTargets.first(where: {
                        projectID(for: $0) == selectedProjectID
                    }) {
                        recorder.selectedTargetID = target.id
                    }
                }
                try? await Task.sleep(nanoseconds: 10_000_000_000)
            }
        }
        .onAppear {
            restoreActiveProject()
            guard hotkey == nil else { return }
            let handler = GlobalHotkey { [recorder] in
                Task { @MainActor in
                    if recorder.isWaiting {
                        recorder.cancelWaiting()
                    } else if recorder.isRecording {
                        await recorder.stop()
                    } else {
                        saveCurrentProject()
                        await recorder.start(destination: destination)
                    }
                }
            }
            do {
                try handler.start()
                hotkey = handler
            } catch {
                hotkeyError = error.localizedDescription
            }
        }
        .onDisappear {
            hotkey?.stop()
            hotkey = nil
        }
        .onChange(of: selectedProjectID) { id in
            guard !restoringProject, !id.isEmpty, let project = projects.project(id: id),
                  !recorder.isRecording else { return }
            restoringProject = true
            recorder.configuration = project.configuration
            destination = URL(fileURLWithPath: project.destinationPath, isDirectory: true)
            Task {
                await recorder.refreshTargets()
                if recorder.configuration.area == .window {
                    // A missing game's window must not be replaced with a different project.
                    recorder.selectedTargetID = recorder.availableTargets.first(where: {
                        projectID(for: $0) == id
                    })?.id ?? ""
                }
                restoringProject = false
            }
        }
        .onChange(of: recorder.selectedTargetID) { _ in
            guard !restoringProject, !recorder.isRecording, recorder.configuration.area == .window,
                  let target = recorder.availableTargets.first(where: { $0.id == recorder.selectedTargetID }) else { return }
            let id = projectID(for: target)
            if let project = projects.project(id: id) {
                projects.selectedProjectID = id
                recorder.configuration = project.configuration
                destination = URL(fileURLWithPath: project.destinationPath, isDirectory: true)
            } else {
                projects.selectedProjectID = ""
            }
        }
        .onChange(of: recorder.configuration.area) { _ in
            Task { await recorder.refreshTargets() }
        }
    }

    private func restoreActiveProject() {
        guard !selectedProjectID.isEmpty, let project = projects.project(id: selectedProjectID),
              !recorder.isRecording else { return }
        restoringProject = true
        recorder.configuration = project.configuration
        destination = URL(fileURLWithPath: project.destinationPath, isDirectory: true)
        Task {
            await recorder.refreshTargets()
            if recorder.configuration.area == .window {
                recorder.selectedTargetID = recorder.availableTargets.first(where: {
                    projectID(for: $0) == selectedProjectID
                })?.id ?? ""
            }
            restoringProject = false
        }
    }

    private func metric(_ label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(value).font(.headline).monospacedDigit()
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func projectID(for target: CaptureTarget) -> String {
        // CaptureTarget names are constructed as "Application — Window title".
        // Use the owning application, never the transient window title.
        let application = target.name.components(separatedBy: " — ").first ?? target.name
        return "window-app:" + application
    }

    private func saveCurrentProject() {
        guard recorder.configuration.area == .window,
              let target = recorder.availableTargets.first(where: { $0.id == recorder.selectedTargetID }) else { return }
        let id = projectID(for: target)
        let name = target.name.components(separatedBy: " — ").first ?? target.name
        projects.save(id: id, name: name, configuration: recorder.configuration, destination: destination)
        projects.selectedProjectID = id
    }

    private var recordingDashboard: some View {
        VStack(alignment: .leading, spacing: 12) {
            let stats = recorder.statistics
            HStack {
                Text("Frames: \(stats.frames)")
                Spacer()
                Text("Size: \(ByteCountFormatter.string(fromByteCount: stats.bytes, countStyle: .file))")
                Spacer()
                Text("Elapsed: \(Int(stats.elapsed)) s")
            }
            .monospacedDigit()
            HStack {
                Text("Keys: \(stats.keys)")
                Spacer()
                Text("Mouse moves: \(stats.moves)")
                Spacer()
                Text("Clicks: \(stats.clicks)")
            }
            .font(.caption)
            if !stats.frameHistory.isEmpty {
                Text("Frames per minute").font(.caption)
                Chart(Array(stats.frameHistory.enumerated()), id: \.offset) { entry in
                    BarMark(x: .value("Minute", entry.offset), y: .value("Frames", entry.element))
                }
                .frame(height: 110)
            }
            if !stats.inputHistory.isEmpty {
                Text("Input events per minute").font(.caption)
                Chart(Array(stats.inputHistory.enumerated()), id: \.offset) { entry in
                    BarMark(x: .value("Minute", entry.offset), y: .value("Events", entry.element))
                }
                .frame(height: 110)
            }
        }
    }

    private func chooseDestination() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url {
            destination = url
        }
    }
}
