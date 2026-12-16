import AppKit
import SwiftUI
import Charts

struct RecorderView: View {
    @ObservedObject var recorder: Recorder
    @ObservedObject var projects: ProjectStore
    @State private var destination: URL = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("GameAINet", isDirectory: true)


    private var selectedProjectID: String { projects.selectedProjectID }
    @State private var showSpeedometers = false
    @State private var restoringProject = false
    @State private var hotkey: GlobalHotkey?
    @State private var hotkeyError: String?

    var body: some View {
        Group {
            if recorder.isRecording || recorder.isWaiting { liveDashboard } else { configurationForm }
        }
        .sheet(isPresented: $showSpeedometers) {
            SpeedometerView(dataset: URL(fileURLWithPath: projects.project(id: selectedProjectID)?.destinationPath ?? destination.path))
        }
        .task {
            await recorder.refreshTargets()
            while !Task.isCancelled {
                recorder.refreshStatistics()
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
                        if let p = projects.project(id: selectedProjectID) { await recorder.start(destination: URL(fileURLWithPath: p.destinationPath)) }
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
        .onChange(of: selectedProjectID) {  restoreActiveProject() }
        .onChange(of: recorder.configuration.area) { 
            Task { await recorder.refreshTargets() }
        }
    }

    private var configurationForm: some View {
        Form {
            if recorder.isRecording || recorder.isWaiting {
                Section("Recording status") {
                    HStack {
                        Text(recorder.status)
                            .font(.headline)
                        Spacer()
                        if recorder.isWaiting {
                            Button("Cancel waiting") { recorder.cancelWaiting() }.buttonStyle(.glass)
                        } else {
                            Button("Stop recording") { Task { await recorder.stop() } }
                        }
                    }
                    recordingDashboard
                }
            } else {
            FullWidthDisclosure("Crop settings") {
                if recorder.configuration.area == .center {
                    Picker("Crop aspect ratio", selection: Binding(
                        get: { recorder.configuration.centerAspectRatio ?? .widescreen },
                        set: { recorder.configuration.centerAspectRatio = $0 }
                    )) {
                        ForEach(CenterAspectRatio.allCases) { ratio in
                            Text(ratio.rawValue).tag(ratio)
                        }
                    }
                    if recorder.configuration.centerAspectRatio == .custom {
                        HStack {
                            Text("Custom width : height")
                            TextField("Width", value: Binding(
                                get: { recorder.configuration.centerCustomWidth ?? 16 },
                                set: { recorder.configuration.centerCustomWidth = $0 }
                            ), format: .number)
                            .frame(width: 65)
                            Text(":")
                            TextField("Height", value: Binding(
                                get: { recorder.configuration.centerCustomHeight ?? 9 },
                                set: { recorder.configuration.centerCustomHeight = $0 }
                            ), format: .number)
                            .frame(width: 65)
                        }
                    }
                    HStack {
                        Text("Center crop size")
                        Slider(value: $recorder.configuration.centerFraction, in: 0.1...1, step: 0.05)
                        Text("\(Int(recorder.configuration.centerFraction * 100))%")
                            .monospacedDigit()
                    }
                    Text("Crop is centered and preserves the selected aspect ratio. Output resolution is configured separately.")
                        .font(.caption).foregroundStyle(.secondary)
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
                Picker("Parallel recording streams", selection: Binding(
                    get: { recorder.configuration.parallelRecordingStreams ?? 1 },
                    set: { recorder.configuration.parallelRecordingStreams = $0 }
                )) {
                    ForEach(1...10, id: \.self) { count in
                        Text("\(count)").tag(count)
                    }
                }
                Text("Total capture: \(recorder.configuration.framesPerSecond * Double(recorder.configuration.parallelRecordingStreams ?? 1), specifier: "%.1f") FPS; each session keeps \(recorder.configuration.framesPerSecond, specifier: "%.1f") FPS.")
                    .font(.caption).foregroundStyle(.secondary)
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

            FullWidthDisclosure("Game audio") {
                Toggle("Record low-quality game audio", isOn: $recorder.configuration.captureGameAudio)
                Text("System/game audio only, no microphone. Saved as 16 kHz mono AAC at 24 kbps for detecting sound events.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            FullWidthDisclosure("Timestamped events") {
                Toggle("Keyboard key down/up", isOn: $recorder.configuration.captureKeyboard)
                Toggle("Mouse button down/up and dragging", isOn: $recorder.configuration.captureMouseButtons)
                Toggle("Mouse movement", isOn: $recorder.configuration.captureMouseMovement)
                Toggle("Scrolling", isOn: $recorder.configuration.captureScroll)
                Text("Events are recorded independently of screenshot frequency. Physical keycodes are stored, not typed characters.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            FullWidthDisclosure("Global recording shortcut") {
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
                                if let p = projects.project(id: selectedProjectID) { await recorder.start(destination: URL(fileURLWithPath: p.destinationPath)) }
                            }
                        }
                        .buttonStyle(.glassProminent)
                        .tint(.red)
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
            FullWidthDisclosure("Speedometer OCR (optional, YOLO + MLP)") {
                Text("After recording, select a rectangle around the speed digits for each session. The wizard uses a middle frame and carries the box forward.")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Configure speedometers for all sessions…") { showSpeedometers = true }
                Button("Equalize dataset…") { launchSpeedWizard(scriptName: "equalize_dataset.py") }
                    .disabled(projects.project(id: selectedProjectID) == nil)
            }
            Section("Last recording") {
                recordingDashboard
            }
            if !recorder.isRecording, let session = recorder.lastSessionURL {
                FullWidthDisclosure("Recorded input distribution") {
                    InputFrequencyChart(directory: session)
                }
            }
            }
        }
        .formStyle(.grouped)
        .padding(12)
        .disabled(recorder.isRecording && recorder.status == "Stopping…")
    }

    private var liveDashboard: some View {
        GeometryReader { area in
            let wide = area.size.width > area.size.height * 1.15
            let stats = recorder.statistics
            VStack(spacing: 14) {
                HStack {
                    Label(recorder.isWaiting ? "Waiting for game" : "Recording", systemImage: "record.circle")
                        .font(.title2.bold())
                        .foregroundStyle(recorder.isRecording ? .red : .primary)
                    Text(recorder.status).lineLimit(2).font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    if recorder.isWaiting {
                        Button("Cancel waiting") { recorder.cancelWaiting() }
                    } else {
                        Button("Stop recording · §") { Task { await recorder.stop() } }
                            .buttonStyle(.glassProminent).tint(.red)
                    }
                }
                Text("Detected source: " + (recorder.selectedSourceDimensions.isEmpty ? "Unknown" : recorder.selectedSourceDimensions))
                    .font(.caption).foregroundStyle(.secondary)
                HStack(spacing: 10) {
                    liveMetric("Frames", String(stats.frames))
                    liveMetric("Elapsed", "\(Int(stats.elapsed)) s")
                    liveMetric("Size", ByteCountFormatter.string(fromByteCount: stats.bytes, countStyle: .file))
                }
                HStack(spacing: 10) {
                    liveMetric("Keyboard events", String(stats.keys))
                    liveMetric("Mouse movements", String(stats.moves))
                    liveMetric("Clicks", String(stats.clicks))
                }
                if wide {
                    HStack(spacing: 12) {
                        liveChart(title: "Frames per minute", values: stats.frameHistory)
                        liveChart(title: "Input events per minute", values: stats.inputHistory)
                    }
                    .frame(maxHeight: .infinity)
                } else {
                    liveChart(title: "Frames per minute", values: stats.frameHistory)
                        .frame(maxHeight: .infinity)
                    liveChart(title: "Input events per minute", values: stats.inputHistory)
                        .frame(maxHeight: .infinity)
                }
                HStack {
                    Text("Global recording shortcut: § / ±")
                    Spacer()
                    if let hotkeyError { Text(hotkeyError).foregroundStyle(.red) }
                }
                .font(.caption).foregroundStyle(.secondary)
            }
            .padding(area.size.width < 600 ? 8 : 14)
            .frame(width: area.size.width, height: area.size.height)
        }
    }

    private func liveMetric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.system(.largeTitle, design: .rounded).weight(.semibold)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.6)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
    }

    private func liveChart(title: String, values: [Int]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.headline)
            if values.isEmpty {
                Label("Waiting for data", systemImage: "chart.bar")
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                Chart(Array(values.enumerated()), id: \.offset) { entry in
                    BarMark(x: .value("Minute", entry.offset + 1), y: .value("Count", entry.element))
                        .foregroundStyle(Color.red.gradient)
                        .cornerRadius(4)
                }
                .frame(maxHeight: .infinity)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
    }

    private func restoreActiveProject() {
        guard !selectedProjectID.isEmpty, let project = projects.project(id: selectedProjectID),
              !recorder.isRecording else { return }
        destination = URL(fileURLWithPath: project.destinationPath, isDirectory: true)
    }

    private func metric(_ label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(value).font(.headline).monospacedDigit()
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func launchSpeedWizard(scriptName: String = "speed_setup.py") {
        guard let project = projects.project(id: selectedProjectID) else { return }
        let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let script = root.appendingPathComponent("training/\(scriptName)")
        let executable = root.appendingPathComponent(".venv/bin/python")
        let task = Process()
        task.executableURL = FileManager.default.fileExists(atPath: executable.path) ? executable : URL(fileURLWithPath: "/usr/bin/python3")
        task.arguments = [script.path, "--dataset", project.destinationPath]
        task.currentDirectoryURL = root
        do { try task.run() } catch { NSLog("GameAINet speed wizard: %@", error.localizedDescription) }
    }

    private func projectID(for target: CaptureTarget) -> String {
        // CaptureTarget names are constructed as "Application — Window title".
        // Use the owning application, never the transient window title.
        let application = target.name.components(separatedBy: " — ").first ?? target.name
        return "window-app:" + application
    }

    private func saveCurrentProject() {
        guard let p = projects.project(id: selectedProjectID) else { return }
        destination = URL(fileURLWithPath: p.destinationPath)
        projects.save(id: p.id, name: p.name, configuration: recorder.configuration, destination: destination)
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
                    BarMark(x: .value("Minute", entry.offset + 1), y: .value("Frames", entry.element)).foregroundStyle(Color.red.gradient).cornerRadius(3)
                }
                .chartXAxisLabel("Recording minute")
                .frame(height: 190)
            }
            if !stats.inputHistory.isEmpty {
                Text("Input events per minute").font(.caption)
                Chart(Array(stats.inputHistory.enumerated()), id: \.offset) { entry in
                    BarMark(x: .value("Minute", entry.offset + 1), y: .value("Events", entry.element)).foregroundStyle(Color.blue.gradient).cornerRadius(3)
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
