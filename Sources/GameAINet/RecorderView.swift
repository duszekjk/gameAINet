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
    @State private var expandedCapture = false
    @State private var expandedScreenshots = false
    @Namespace private var glassNamespace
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
                try? await Task.sleep(nanoseconds: 1_000_000_000)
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
        GeometryReader { viewport in
            WorkspaceSurface(accent: .red) {
                HStack(alignment: .center, spacing: 20) {
                    VStack(alignment: .leading, spacing: 6) {
                        Label("Recording studio", systemImage: "record.circle").font(.largeTitle.bold())
                        Text("Capture gameplay and synchronized controls").foregroundStyle(.secondary)
                        Label(recorder.status, systemImage: "circle.fill").font(.callout).foregroundStyle(.secondary)
                    }
                    Spacer()
                    ShortcutKeyHint(key: "§ / ±", action: "Start / stop recording")
                }
                .padding(14)
                .glassEffect(in: .rect(cornerRadius: 18))
                if let hotkeyError { Text(hotkeyError).foregroundStyle(.red).textSelection(.enabled) }
                if let error = recorder.errorText { Text(error).foregroundStyle(.red).textSelection(.enabled) }
                GlassEffectContainer(spacing: 12) {
                WorkspaceMosaic(viewport: viewport.size) {
                    WorkspacePanel(title: "Capture source", icon: "macwindow", infoTopic: "capture-source", settingsColumns: true) {
                        if recorder.configuration.area == .center {
                            Button(expandedCapture ? "Show less" : "More settings", systemImage: expandedCapture ? "chevron.up" : "chevron.down") { withAnimation(.spring(response: 0.45, dampingFraction: 0.82)) { expandedCapture.toggle() } }.buttonStyle(.borderless)
                        }
                        WorkspaceSettingsColumns(expanded: expandedCapture) {
                        Picker("Area", selection: $recorder.configuration.area) {
                            ForEach(CaptureArea.allCases) { Text($0.rawValue).tag($0) }
                        }
                        HStack {
Picker("Window or display", selection: $recorder.selectedTargetID) {
                            Text("Choose a source").tag("")
                            ForEach(recorder.availableTargets) { Text($0.name).tag($0.id) }
                        }
Button { Task { await recorder.refreshTargets() } } label: { Image(systemName: "arrow.clockwise") }.buttonStyle(.glass).help("Refresh sources")
}
                        if expandedCapture && recorder.configuration.area == .center {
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
                }
                        }
                    }.glassEffectID("capture", in: glassNamespace).workspaceCell(expandedCapture && recorder.configuration.area == .center ? .medium : .small)
                    WorkspacePanel(title: "Screenshots", icon: "camera", settingsColumns: true) {
                        Button(expandedScreenshots ? "Show less" : "More settings", systemImage: expandedScreenshots ? "chevron.up" : "chevron.down") { withAnimation(.spring(response: 0.45, dampingFraction: 0.82)) { expandedScreenshots.toggle() } }.buttonStyle(.borderless)
                        WorkspaceSettingsColumns(expanded: expandedScreenshots) {
                        Picker("Resolution", selection: $recorder.configuration.outputSize) {
                    ForEach(OutputSize.allCases) { Text($0.rawValue).tag($0) }
                }
                if expandedScreenshots && recorder.configuration.outputSize == .custom {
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
                if expandedScreenshots {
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
                Picker("Discard recordings shorter than", selection: Binding(
                    get: { recorder.configuration.minimumRecordingSeconds ?? 10 },
                    set: { recorder.configuration.minimumRecordingSeconds = $0 }
                )) {
                    Text("Disabled").tag(0)
                    ForEach([5, 10, 15, 20, 25], id: \.self) { seconds in
                        Text("\(seconds) seconds").tag(seconds)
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
                        }
                    }.glassEffectID("screenshots", in: glassNamespace).workspaceCell(expandedScreenshots ? .medium : .small)
                    WorkspacePanel(title: "Recorded controls", icon: "keyboard", infoTopic: "recorded-controls", settingsColumns: true) {
                        WorkspaceSettingsColumns(expanded: true) {
                        Toggle("Keyboard key down/up", isOn: $recorder.configuration.captureKeyboard)
                Toggle("Mouse button down/up and dragging", isOn: $recorder.configuration.captureMouseButtons)
                Toggle("Mouse movement", isOn: $recorder.configuration.captureMouseMovement)
                Toggle("Scrolling", isOn: $recorder.configuration.captureScroll)
                Toggle("Game audio", isOn: $recorder.configuration.captureGameAudio)
                    .help("System/game audio only; 16 kHz mono AAC at 24 kbps.")
                        }
                    }.glassEffectID("controls", in: glassNamespace).workspaceCell(.medium)
                    WorkspacePanel(title: "Recording folder", icon: "folder") {
                        Text(destination.path).font(.caption).lineLimit(2).truncationMode(.middle).help(destination.path)
                        Button("Change folder…") { chooseDestination(); saveCurrentProject() }
                        if let path = recorder.lastSessionURL {
                            Button("Reveal last session") { NSWorkspace.shared.activateFileViewerSelecting([path]) }
                        }
                    }.glassEffectID("dataset", in: glassNamespace).workspaceCell(.small)
                    WorkspaceAction(title: "Speedometers", icon: "speedometer") { showSpeedometers = true }.workspaceCell(.tiny)
                    WorkspaceAction(title: "Equalize dataset", icon: "square.split.2x1") { launchSpeedWizard(scriptName: "equalize_dataset.py") }
                        .disabled(projects.project(id: selectedProjectID) == nil).workspaceCell(.tiny)
                    WorkspaceAction(title: "Start recording", icon: "record.circle") {
                        Task {
                            saveCurrentProject()
                            if let p = projects.project(id: selectedProjectID) { await recorder.start(destination: URL(fileURLWithPath: p.destinationPath)) }
                        }
                    }.keyboardShortcut("r", modifiers: [.command]).disabled(recorder.availableTargets.isEmpty).workspaceCell(.tiny)
                }
                }
                if recorder.lastSessionURL != nil {
                    WorkspacePanel(title: "Last recording", icon: "chart.bar.xaxis") { recordingDashboard }
                }
                if let session = recorder.lastSessionURL {
                    FullWidthDisclosure("Recorded input distribution") { InputFrequencyChart(directory: session) }
                }

            }
        }
    }

    private var liveDashboard: some View {
        GeometryReader { viewport in
            WorkspaceSurface(accent: .red) {
                WorkspaceGlassBar {
                    Label(recorder.isWaiting ? "Waiting for game" : "Recording", systemImage: "record.circle")
                        .font(.headline)
                        .foregroundStyle(recorder.isRecording ? .red : .primary)
                    Spacer()
                    ShortcutKeyHint(key: "§ / ±", action: recorder.isWaiting ? "Cancel waiting" : "Stop recording")
                }
                Text(recorder.status).font(.callout)
                if let error = recorder.errorText { Text(error).foregroundStyle(.red) }
                if let hotkeyError { Text(hotkeyError).foregroundStyle(.red) }
                GlassEffectContainer(spacing: 12) {
                WorkspaceMosaic(viewport: viewport.size) {
                    liveMetric("Recorded frames", recorder.statistics.frames.formatted()).workspaceCell(.small)
                    WorkspaceAction(title: recorder.isWaiting ? "Cancel waiting" : "Stop recording", icon: "stop.circle", active: true) {
                        Task { if recorder.isWaiting { recorder.cancelWaiting() } else { await recorder.stop() } }
                    }.workspaceCell(.tiny)
                    WorkspaceMetric(label: "FPS", value: recorder.statistics.fpsHistory.last.map { String($0) } ?? "—").workspaceCell(.tiny)
                    WorkspaceMetric(label: "Resolution", value: recorder.selectedSourceDimensions).workspaceCell(.small)
                    WorkspaceMetric(label: "Elapsed", value: "\(Int(recorder.statistics.elapsed)) s").workspaceCell(.tiny)
                    WorkspaceMetric(label: "Size", value: ByteCountFormatter.string(fromByteCount: recorder.statistics.bytes, countStyle: .file)).workspaceCell(.small)
                    WorkspaceMetric(label: "Keys", value: String(recorder.statistics.keys)).workspaceCell(.small)
                    WorkspaceMetric(label: "Mouse moves", value: String(recorder.statistics.moves)).workspaceCell(.small)
                    WorkspaceMetric(label: "Clicks", value: String(recorder.statistics.clicks)).workspaceCell(.small)
                }
                WorkspaceMosaic(viewport: viewport.size) {
                    liveChart(title: "Frames per second", values: recorder.statistics.fpsHistory).workspaceCell(.medium)
                    liveChart(title: "Input events per second", values: recorder.statistics.eventRateHistory).workspaceCell(.medium)
                }
                }
            }
        }
    }

    private func liveMetric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.system(size: 96, weight: .bold, design: .rounded)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.2).frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassEffect(in: .rect(cornerRadius: 20))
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
                    LineMark(x: .value("Second", entry.offset + 1), y: .value("Rate", entry.element))
                        .foregroundStyle(Color.red)
                    PointMark(x: .value("Second", entry.offset + 1), y: .value("Rate", entry.element))
                        .foregroundStyle(Color.red).symbolSize(8)
                }
                .frame(maxHeight: .infinity)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .glassEffect(in: .rect(cornerRadius: 20))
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
            if !stats.fpsHistory.isEmpty {
                Text("Frames per second").font(.caption)
                Chart(Array(stats.fpsHistory.enumerated()), id: \.offset) { entry in
                    LineMark(x: .value("Second", entry.offset + 1), y: .value("Frames", entry.element)).foregroundStyle(Color.red).symbol(.circle)
                }
                .chartXAxisLabel("Recording second")
                .frame(height: 190)
            }
            if !stats.eventRateHistory.isEmpty {
                Text("Input events per second").font(.caption)
                Chart(Array(stats.eventRateHistory.enumerated()), id: \.offset) { entry in
                    LineMark(x: .value("Second", entry.offset + 1), y: .value("Events", entry.element)).foregroundStyle(Color.blue).symbol(.circle)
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
