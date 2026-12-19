#if os(macOS)
import AppKit
#endif
import SwiftUI
import Charts

struct RecorderView: View {
    @ObservedObject var recorder: Recorder
    var session: ProjectSessionBindings = .local
    @ObservedObject var projects: ProjectStore
    @State private var destination: URL = FileManager.default.urls(for: Self.defaultDestinationDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("GameAINet", isDirectory: true)
    private static var defaultDestinationDirectory: FileManager.SearchPathDirectory {
#if os(macOS)
        .moviesDirectory
#else
        .documentDirectory
#endif
    }


    private var selectedProjectID: String { projects.selectedProjectID }
    @State private var showSpeedometers = false
    @State private var expandedCapture = false
    @State private var expandedScreenshots = false
    @Namespace private var glassNamespace
    @State private var restoringProject = false
#if os(macOS)
    @State private var hotkey: GlobalHotkey?
#endif
    @State private var hotkeyError: String?

    var body: some View {
        Group {
            if recorder.isRecording || recorder.isWaiting { liveDashboard } else { configurationForm }
        }
#if os(macOS)
        .sheet(isPresented: $showSpeedometers) {
            SpeedometerView(dataset: URL(fileURLWithPath: projects.project(id: selectedProjectID)?.destinationPath ?? destination.path))
        }
#endif
        .task {
            await recorder.refreshTargets()
            while !Task.isCancelled {
                recorder.refreshStatistics()
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
        .onAppear {
            restoreActiveProject()
#if os(macOS)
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
#endif
        }
        .onDisappear {
#if os(macOS)
            hotkey?.stop()
            hotkey = nil
#endif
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
                        Text(recordingSubtitle).foregroundStyle(.secondary)
                        Label(recorder.status, systemImage: "circle.fill").font(.callout).foregroundStyle(.secondary)
                    }
                    Spacer()
#if os(macOS)
                    ShortcutKeyHint(key: "§ / ±", action: "Start / stop recording")
#endif
                }
                .padding(14)
                .glassEffect(in: .rect(cornerRadius: 18))
                if let hotkeyError { Text(hotkeyError).foregroundStyle(.red).textSelection(.enabled) }
                if let error = recorder.errorText { Text(error).foregroundStyle(.red).textSelection(.enabled) }
                GlassEffectContainer(spacing: 12) {
                WorkspaceMosaic(viewport: viewport.size) {
                    WorkspacePanel(title: "Capture source", icon: "camera", infoTopic: "capture-source", settingsColumns: true) {
#if os(macOS)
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
#else
                        ForEach(recorder.availableCameras) { camera in
                            Toggle(camera.name, isOn: Binding(
                                get: { (recorder.configuration.mobileCameraIDs ?? []).contains(camera.id) },
                                set: { enabled in
                                    var ids = recorder.configuration.mobileCameraIDs ?? []
                                    if enabled && !ids.contains(camera.id) { ids.append(camera.id) }
                                    if !enabled { ids.removeAll { $0 == camera.id } }
                                    recorder.configuration.mobileCameraIDs = ids
                                }
                            )).disabled(!recorder.canSelectCamera(camera.id))
                        }
                        Button("Refresh cameras") { Task { await recorder.refreshTargets() } }
#endif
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
                Picker("Frames per second", selection: session.number($recorder.configuration.framesPerSecond, field: "record.fps")) {
                    ForEach(RecorderConfiguration.frameRateOptions, id: \.self) { rate in
                        Text(rate.formatted(.number.precision(.fractionLength(0...1))) + " FPS").tag(rate)
                    }
                }
                if expandedScreenshots {
#if os(macOS)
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
#endif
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
                    WorkspacePanel(title: recordedInputsTitle, icon: "keyboard", infoTopic: "recorded-controls", settingsColumns: true) {
                        WorkspaceSettingsColumns(expanded: true) {
#if os(macOS)
                        Toggle("Keyboard key down/up", isOn: session.toggle($recorder.configuration.captureKeyboard, field: "record.keyboard"))
                Toggle("Mouse button down/up and dragging", isOn: session.toggle($recorder.configuration.captureMouseButtons, field: "record.mouseButtons"))
                Toggle("Mouse movement", isOn: session.toggle($recorder.configuration.captureMouseMovement, field: "record.mouseMovement"))
                Toggle("Scrolling", isOn: session.toggle($recorder.configuration.captureScroll, field: "record.scroll"))
                Toggle("Game audio", isOn: session.toggle($recorder.configuration.captureGameAudio, field: "record.audio"))
                    .help("System/game audio only; 16 kHz mono AAC at 24 kbps.")
#else
                        sensorToggle("Accelerometer", "accelerometer", \.accelerometer)
                        sensorToggle("Gyroscope", "gyroscope", \.gyroscope)
                        sensorToggle("Device motion", "deviceMotion", \.deviceMotion)
                        sensorToggle("GPS location", "location", \.location)
                        sensorToggle("GPS speed", "speed", \.speed)
                        sensorToggle("Compass", "compass", \.compass)
                        sensorToggle("Barometer", "barometer", \.barometer)
#endif
                        }
                    }.glassEffectID("controls", in: glassNamespace).workspaceCell(.medium)
                    WorkspacePanel(title: "Recording folder", icon: "folder") {
                        Text(destination.path).font(.caption).lineLimit(2).truncationMode(.middle).help(destination.path)
#if os(macOS)
                        Button("Change folder…") { chooseDestination(); saveCurrentProject() }
                        if let path = recorder.lastSessionURL {
                            Button("Reveal last session") { NSWorkspace.shared.activateFileViewerSelecting([path]) }
                        }
#endif
                    }.glassEffectID("dataset", in: glassNamespace).workspaceCell(.small)
#if os(macOS)
                    WorkspaceAction(title: "Speedometers", icon: "speedometer") { showSpeedometers = true }.workspaceCell(.tiny)
                    WorkspaceAction(title: "Equalize dataset", icon: "square.split.2x1") { launchSpeedWizard(scriptName: "equalize_dataset.py") }
                        .disabled(projects.project(id: selectedProjectID) == nil).workspaceCell(.tiny)
#endif
                    WorkspaceAction(title: "Start recording", icon: "record.circle") {
                        Task {
                            saveCurrentProject()
                            if let p = projects.project(id: selectedProjectID) { await recorder.start(destination: URL(fileURLWithPath: p.destinationPath)) }
                        }
                    }.keyboardShortcut("r", modifiers: [.command]).disabled(!hasCaptureSource).workspaceCell(.tiny)
                }
                }
                if recorder.lastSessionURL != nil {
                    WorkspacePanel(title: "Last recording", icon: "chart.bar.xaxis") { recordingDashboard }
                }
#if os(macOS)
                if let session = recorder.lastSessionURL {
                    FullWidthDisclosure("Recorded input distribution") { InputFrequencyChart(directory: session) }
                }
#endif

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
#if os(macOS)
                    ShortcutKeyHint(key: "§ / ±", action: recorder.isWaiting ? "Cancel waiting" : "Stop recording")
#endif
                }
                Text(recorder.status).font(.callout)
                Text(recorder.selectedSourceDimensions).font(.caption).foregroundStyle(.secondary)
                if let error = recorder.errorText { Text(error).foregroundStyle(.red) }
                if let hotkeyError { Text(hotkeyError).foregroundStyle(.red) }
                GlassEffectContainer(spacing: 12) {
                WorkspaceMosaic(viewport: viewport.size) {
                    WorkspaceAction(title: recorder.isWaiting ? "Cancel waiting" : "Stop recording", icon: "stop.circle", active: true) {
                        Task { if recorder.isWaiting { recorder.cancelWaiting() } else { await recorder.stop() } }
                    }.workspaceCell(.tiny)
                    liveChart(title: "Frames per minute", values: recorder.statistics.frameHistory).workspaceCell(.large)
                    liveChart(title: "Input events per minute", values: recorder.statistics.inputHistory).workspaceCell(.large)
                    WorkspaceMetric(label: "Frames", value: String(recorder.statistics.frames)).workspaceCell(.small)
                    WorkspaceMetric(label: "Elapsed", value: "\(Int(recorder.statistics.elapsed)) s").workspaceCell(.small)
                    WorkspaceMetric(label: "Size", value: ByteCountFormatter.string(fromByteCount: recorder.statistics.bytes, countStyle: .file)).workspaceCell(.small)
#if os(macOS)
                    WorkspaceMetric(label: "Keys", value: String(recorder.statistics.keys)).workspaceCell(.small)
                    WorkspaceMetric(label: "Mouse moves", value: String(recorder.statistics.moves)).workspaceCell(.small)
                    WorkspaceMetric(label: "Clicks", value: String(recorder.statistics.clicks)).workspaceCell(.small)
#else
                    WorkspaceMetric(label: "Sensor samples", value: String(recorder.statistics.sensorSamples)).workspaceCell(.small)
#endif
                }
                }
            }
        }
    }

    private func liveMetric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.system(.largeTitle, design: .rounded).weight(.semibold)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.6)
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
                    BarMark(x: .value("Minute", entry.offset + 1), y: .value("Count", entry.element))
                        .foregroundStyle(Color.red.gradient)
                        .cornerRadius(4)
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

#if os(macOS)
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

#endif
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
 #if os(macOS)
            HStack {
                Text("Keys: \(stats.keys)")
                Spacer()
                Text("Mouse moves: \(stats.moves)")
                Spacer()
                Text("Clicks: \(stats.clicks)")
            }
            .font(.caption)
#else
            Text("Sensor samples: \(stats.sensorSamples)").font(.caption)
#endif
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

#if os(macOS)
    private func chooseDestination() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url {
            destination = url
        }
    }
#endif
    private var recordingSubtitle: String {
#if os(macOS)
        "Capture gameplay and synchronized controls"
#else
        "Capture cameras and synchronized device sensors"
#endif
    }
    private var recordedInputsTitle: String {
#if os(macOS)
        "Recorded controls"
#else
        "Recorded sensors"
#endif
    }
    private var hasCaptureSource: Bool {
#if os(macOS)
        !recorder.availableTargets.isEmpty
#else
        !(recorder.configuration.mobileCameraIDs ?? []).isEmpty
#endif
    }
#if os(iOS)
    private func sensorToggle(_ title: String, _ key: String, _ path: WritableKeyPath<MobileSensorConfiguration, Bool>) -> some View {
        Toggle(title, isOn: Binding(get: {
            (recorder.configuration.mobileSensors ?? MobileSensorConfiguration())[keyPath: path]
        }, set: { value in
            var config = recorder.configuration.mobileSensors ?? MobileSensorConfiguration()
            config[keyPath: path] = value
            recorder.configuration.mobileSensors = config
        })).disabled(recorder.sensorAvailability[key] != true)
    }
#endif
}
