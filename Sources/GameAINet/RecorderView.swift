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
    private var displayConfig: RecorderConfiguration { session.remoteConfiguration(recorder.configuration) }
    private var mobileHost: Bool {
#if os(iOS)
        return !session.isRemote || session.hostPlatform == .iPad || session.hostPlatform == .iPhone
#else
        return session.isRemote && (session.hostPlatform == .iPad || session.hostPlatform == .iPhone)
#endif
    }
    private var hostCameras: [(id: String, name: String, selected: Bool, canSelect: Bool)] {
        session.objects("record.cameras").compactMap { fields in
            guard case .text(let id)? = fields["id"],
                  case .text(let name)? = fields["name"],
                  case .bool(let selected)? = fields["selected"],
                  case .bool(let canSelect)? = fields["canSelect"] else { return nil }
            return (id, name, selected, canSelect)
        }
    }
    private func hostSensorEnabled(_ key: String) -> Bool {
        guard case .object(let values)? = session.value("record.sensors"),
              case .bool(let enabled)? = values[key] else { return false }
        return enabled
    }
    private func hostSensorAvailable(_ key: String) -> Bool {
        guard case .object(let values)? = session.value("record.sensorAvailability"),
              case .bool(let available)? = values[key] else { return false }
        return available
    }
    private func remoteSensorToggle(_ title: String, _ key: String) -> some View {
        Toggle(title, isOn: Binding(get: { hostSensorEnabled(key) }, set: { enabled in
            session.action("record.sensor", arguments: ["key": .text(key), "enabled": .bool(enabled)]) {}
        })).disabled(!hostSensorAvailable(key))
    }
    private var mobileHostCameras: some View {
        ForEach(hostCameras, id: \.id) { camera in
            Toggle(camera.name, isOn: Binding(get: { camera.selected }, set: { enabled in
                session.action("record.camera", arguments: ["id": .text(camera.id), "enabled": .bool(enabled)]) {}
            })).disabled(!camera.canSelect && !camera.selected)
        }
    }
    private var mobileHostSensors: some View {
        Group {
            remoteSensorToggle("Accelerometer", "accelerometer")
            remoteSensorToggle("Gyroscope", "gyroscope")
            remoteSensorToggle("Device motion", "deviceMotion")
            remoteSensorToggle("GPS location", "location")
            remoteSensorToggle("GPS speed", "speed")
            remoteSensorToggle("Compass", "compass")
            remoteSensorToggle("Barometer", "barometer")
        }
    }
    private var recording: Bool { session.bool("record.recording", fallback: recorder.isRecording) }
    private var waiting: Bool { session.bool("record.waiting", fallback: recorder.isWaiting) }
    private var recordingStatus: String { session.string("record.status", fallback: recorder.status) }
    private var recordingError: String? {
        if session.isRemote {
            guard case .text(let error)? = session.value("record.error") else { return nil }
            return error
        }
        return recorder.errorText
    }
    private var displayStats: RecordingSnapshot {
        guard session.isRemote else { return recorder.statistics }
        var stats = RecordingSnapshot()
        stats.frames = session.integerValue("record.frames", fallback: 0)
        stats.bytes = Int64(session.string("record.bytes", fallback: "0")) ?? 0
        stats.elapsed = session.doubleValue("record.elapsed", fallback: 0)
        stats.keys = session.integerValue("record.keys", fallback: 0)
        stats.moves = session.integerValue("record.moves", fallback: 0)
        stats.clicks = session.integerValue("record.clicks", fallback: 0)
        stats.scrolls = session.integerValue("record.scrolls", fallback: 0)
        stats.sensorSamples = session.integerValue("record.sensorSamples", fallback: 0)
        stats.fpsHistory = session.integers("record.fpsHistory", fallback: [])
        stats.eventRateHistory = session.integers("record.eventRateHistory", fallback: [])
        stats.frameHistory = session.integers("record.frameHistory", fallback: [])
        stats.inputHistory = session.integers("record.inputHistory", fallback: [])
        return stats
    }
    private var selectedRemoteTarget: Binding<String> {
        Binding(get: { session.isRemote ? session.string("record.target", fallback: "") : localTargetID },
                set: { target in session.action("record.target", arguments: ["value": .text(target)]) {
#if os(macOS)
                    recorder.selectedTargetID = target
#endif
                } })
    }
    private var localTargetID: String {
#if os(macOS)
        recorder.selectedTargetID
#else
        ""
#endif
    }
    private var remoteTargets: [(id: String, name: String)] {
        guard session.isRemote, case .array(let targets)? = session.value("record.targets") else {
#if os(macOS)
            return session.isRemote ? [] : recorder.availableTargets.map { ($0.id, $0.name) }
#else
            return []
#endif
        }
        return targets.compactMap {
            guard case .object(let data) = $0,
                  case .text(let id)? = data["id"],
                  case .text(let name)? = data["name"] else { return nil }
            return (id, name)
        }
    }
    private func startRecording() {
        session.action("record.start") {
            Task {
                saveCurrentProject()
                if let p = projects.project(id: selectedProjectID) {
                    await recorder.start(destination: URL(fileURLWithPath: p.destinationPath))
                }
            }
        }
    }
    private func stopRecording() {
        session.action("record.stop") {
            Task {
                if recorder.isWaiting { recorder.cancelWaiting() }
                else { await recorder.stop() }
            }
        }
    }
    @State private var confirmEqualize = false
    @State private var equalizeError: String?
    @State private var showSpeedometers = false
    @State private var captureAnimating = false
    @State private var screenshotsAnimating = false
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
            if recording || waiting { liveDashboard } else { configurationForm }
        }
#if os(macOS)
        .sheet(isPresented: $showSpeedometers) {
            SpeedometerView(dataset: URL(fileURLWithPath: projects.project(id: selectedProjectID)?.destinationPath ?? destination.path))
        }
#endif
        .confirmationDialog("Equalize dataset?", isPresented: $confirmEqualize, titleVisibility: .visible) {
            Button("Equalize dataset") {
                session.action("record.equalize") {
#if os(macOS)
                    do { try Self.launchEqualization(dataset: destination.path) }
                    catch { equalizeError = error.localizedDescription }
#endif
                }
            }
        } message: { Text("Split longer sessions and retain originals outside the dataset.") }
        .alert("Equalize dataset", isPresented: Binding(get: { equalizeError != nil }, set: { if !$0 { equalizeError = nil } })) {
            Button("OK") { equalizeError = nil }
        } message: { Text(equalizeError ?? "") }
        .task {
            guard !session.isRemote else { return }
            await recorder.refreshTargets()

        }
        .onAppear {
            if !session.isRemote { restoreActiveProject() }
#if os(macOS)
            guard !session.isRemote, hotkey == nil else { return }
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
        .onChange(of: selectedProjectID) { if !session.isRemote { restoreActiveProject() } }
        .onChange(of: recorder.configuration.area) { 
            if !session.isRemote { Task { await recorder.refreshTargets() } }
        }
    }

    private var configurationForm: some View {
        GeometryReader { viewport in
            WorkspaceSurface(accent: .red) {
                HStack(alignment: .center, spacing: 20) {
                    VStack(alignment: .leading, spacing: 6) {
                        Label("Recording studio", systemImage: "record.circle").font(.largeTitle.bold())
                        Text(recordingSubtitle).foregroundStyle(.secondary)
                        Label(recordingStatus, systemImage: "circle.fill").font(.callout).foregroundStyle(.secondary)
                    }
                    Spacer()
#if os(macOS)
                    ShortcutKeyHint(key: "§ / ±", action: "Start / stop recording")
#endif
                }
                .padding(14)
                .glassEffect(in: .rect(cornerRadius: 18))
                if !session.isRemote, let hotkeyError { Text(hotkeyError).foregroundStyle(.red).textSelection(.enabled) }
                if let error = recordingError { Text(error).foregroundStyle(.red).textSelection(.enabled) }
                GlassEffectContainer(spacing: 12) {
                WorkspaceMosaic(viewport: viewport.size) {
                    WorkspacePanel(title: "Capture source", icon: "camera", infoTopic: "capture-source", settingsColumns: true) {
                        if !mobileHost {
                        if displayConfig.area == .center {
                            Button(expandedCapture ? "Show less" : "More settings", systemImage: expandedCapture ? "chevron.up" : "chevron.down") { guard !captureAnimating else { return }; captureAnimating = true; withAnimation(.spring(response: 0.45, dampingFraction: 0.82), completionCriteria: .removed) { expandedCapture.toggle() } completion: { captureAnimating = false } }.buttonStyle(.borderless).disabled(captureAnimating)
                        }
                        WorkspaceSettingsColumns(expanded: expandedCapture) {
                        RecordingSettingsPicker("Area", selection: Binding(get: { displayConfig.area }, set: { newValue in
                            session.set("record.area", .text(newValue.rawValue)) { recorder.configuration.area = newValue }
                        })) {
                            ForEach(CaptureArea.allCases) { Text($0.rawValue).tag($0) }
                        }
                        HStack {
WorkspaceCaptureSourcePicker(selection: selectedRemoteTarget, options: remoteTargets.map { .init(id: $0.id, name: $0.name) })
Button { session.action("record.refreshTargets") { Task { await recorder.refreshTargets() } } } label: { Image(systemName: "arrow.clockwise") }.buttonStyle(.glass).help("Refresh sources")
}
                        if expandedCapture && displayConfig.area == .center {
                    RecordingSettingsPicker("Crop aspect ratio", selection: Binding(
                        get: { displayConfig.centerAspectRatio ?? .widescreen },
                        set: { ratio in session.set("record.aspectRatio", .text(ratio.rawValue)) { recorder.configuration.centerAspectRatio = ratio } }
                    )) {
                        ForEach(CenterAspectRatio.allCases) { ratio in
                            Text(ratio.rawValue).tag(ratio)
                        }
                    }
                    if displayConfig.centerAspectRatio == .custom {
                        HStack {
                            Text("Custom width : height")
                            TextField("Width", value: Binding(
                                get: { displayConfig.centerCustomWidth ?? 16 },
                                set: { width in session.set("record.customWidth", .number(width)) { recorder.configuration.centerCustomWidth = width } }
                            ), format: .number)
                            .frame(width: 65)
                            Text(":")
                            TextField("Height", value: Binding(
                                get: { displayConfig.centerCustomHeight ?? 9 },
                                set: { height in session.set("record.customHeight", .number(height)) { recorder.configuration.centerCustomHeight = height } }
                            ), format: .number)
                            .frame(width: 65)
                        }
                    }
                    HStack {
                        Text("Center crop size")
                        Slider(value: session.number($recorder.configuration.centerFraction, field: "record.centerFraction"), in: 0.1...1, step: 0.05)
                        Text("\(Int(displayConfig.centerFraction * 100))%")
                            .monospacedDigit()
                    }
                }
                        }
                        } else if session.isRemote {
                            mobileHostCameras
                        } else {
#if os(iOS)
                        ForEach(recorder.availableCameras) { camera in
                            Toggle(camera.name, isOn: Binding(
                                get: { (displayConfig.mobileCameraIDs ?? []).contains(camera.id) },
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
                        }
                    }.glassEffectID("capture", in: glassNamespace).workspaceCell(!mobileHost && expandedCapture && displayConfig.area == .center ? .medium : .small)
                    WorkspacePanel(title: "Screenshots", icon: "camera", settingsColumns: true) {
                        Button(expandedScreenshots ? "Show less" : "More settings", systemImage: expandedScreenshots ? "chevron.up" : "chevron.down") { guard !screenshotsAnimating else { return }; screenshotsAnimating = true; withAnimation(.spring(response: 0.45, dampingFraction: 0.82), completionCriteria: .removed) { expandedScreenshots.toggle() } completion: { screenshotsAnimating = false } }.buttonStyle(.borderless).disabled(screenshotsAnimating)
                        WorkspaceSettingsColumns(expanded: expandedScreenshots) {
                        RecordingSettingsPicker("Resolution", selection: Binding(get: { displayConfig.outputSize }, set: { newValue in session.set("record.outputSize", .text(newValue.rawValue)) { recorder.configuration.outputSize = newValue } })) {
                    ForEach(OutputSize.allCases) { Text($0.rawValue).tag($0) }
                }
                if expandedScreenshots && displayConfig.outputSize == .custom {
                    RecordingSettingsPicker("Preset resolution", selection: Binding(get: { displayConfig.resolutionPreset }, set: { newValue in session.set("record.resolutionPreset", .text(newValue.rawValue)) { recorder.configuration.resolutionPreset = newValue } })) {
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
                RecordingSettingsPicker("Frames per second", selection: session.number($recorder.configuration.framesPerSecond, field: "record.fps")) {
                    ForEach(RecorderConfiguration.frameRateOptions, id: \.self) { rate in
                        Text(rate.formatted(.number.precision(.fractionLength(0...1))) + " FPS").tag(rate)
                    }
                }
                if expandedScreenshots {
                if !mobileHost {
                RecordingSettingsPicker("Parallel recording streams", selection: Binding(
                    get: { displayConfig.parallelRecordingStreams ?? 1 },
                    set: { streams in session.set("record.parallelStreams", .integer(streams)) { recorder.configuration.parallelRecordingStreams = streams } }
                )) {
                    ForEach(1...10, id: \.self) { count in
                        Text("\(count)").tag(count)
                    }
                }
                Text("Total capture: \(displayConfig.framesPerSecond * Double(displayConfig.parallelRecordingStreams ?? 1), specifier: "%.1f") FPS; each session keeps \(displayConfig.framesPerSecond, specifier: "%.1f") FPS.")
                    .font(.caption).foregroundStyle(.secondary)
                }
                RecordingSettingsPicker("Image format", selection: Binding(get: { displayConfig.imageEncoding }, set: { format in session.set("record.imageEncoding", .text(format.rawValue)) { recorder.configuration.imageEncoding = format } })) {
                    ForEach(ImageEncoding.allCases) { Text($0.rawValue).tag($0) }
                }
                if displayConfig.imageEncoding == .jpeg {
                    HStack {
                        Text("JPEG quality")
                        Slider(value: session.number($recorder.configuration.jpegQuality, field: "record.jpegQuality"), in: 0.3...1)
                        Text("\(Int(displayConfig.jpegQuality * 100))%")
                    }
                }
                }
                        }
                    }.glassEffectID("screenshots", in: glassNamespace).workspaceCell(expandedScreenshots ? .medium : .small)
                    WorkspacePanel(title: recordedInputsTitle, icon: "keyboard", infoTopic: "recorded-controls", settingsColumns: true) {
                        WorkspaceSettingsColumns(expanded: true) {
#if os(macOS)
                        if mobileHost { mobileHostSensors } else {
                        Toggle("Keyboard key down/up", isOn: session.toggle($recorder.configuration.captureKeyboard, field: "record.keyboard"))
                Toggle("Mouse button down/up and dragging", isOn: session.toggle($recorder.configuration.captureMouseButtons, field: "record.mouseButtons"))
                Toggle("Mouse movement", isOn: session.toggle($recorder.configuration.captureMouseMovement, field: "record.mouseMovement"))
                Toggle("Scrolling", isOn: session.toggle($recorder.configuration.captureScroll, field: "record.scroll"))
                Toggle("Game audio", isOn: session.toggle($recorder.configuration.captureGameAudio, field: "record.audio"))
                    .help("System/game audio only; 16 kHz mono AAC at 24 kbps.")
                        }
#else
                        if session.isRemote && !mobileHost {
                            Toggle("Keyboard key down/up", isOn: session.toggle(.constant(false), field: "record.keyboard"))
                            Toggle("Mouse button down/up and dragging", isOn: session.toggle(.constant(false), field: "record.mouseButtons"))
                            Toggle("Mouse movement", isOn: session.toggle(.constant(false), field: "record.mouseMovement"))
                            Toggle("Scrolling", isOn: session.toggle(.constant(false), field: "record.scroll"))
                            Toggle("Game audio", isOn: session.toggle(.constant(false), field: "record.audio"))
                        } else if session.isRemote {
                            mobileHostSensors
                        } else {
                        sensorToggle("Accelerometer", "accelerometer", \.accelerometer)
                        sensorToggle("Gyroscope", "gyroscope", \.gyroscope)
                        sensorToggle("Device motion", "deviceMotion", \.deviceMotion)
                        sensorToggle("GPS location", "location", \.location)
                        sensorToggle("GPS speed", "speed", \.speed)
                        sensorToggle("Compass", "compass", \.compass)
                        sensorToggle("Barometer", "barometer", \.barometer)
                        }
#endif
                        }
                    }.glassEffectID("controls", in: glassNamespace).workspaceCell(.medium)
                    WorkspacePanel(title: "Recording folder", icon: "folder") {
                        Text(session.isRemote ? session.string("record.destination", fallback: "") : destination.path).font(.caption).lineLimit(2).truncationMode(.middle)
#if os(macOS)
                        if !session.isRemote { Button("Change folder…") { chooseDestination(); saveCurrentProject() } }
                        if !session.isRemote, let path = recorder.lastSessionURL {
                            Button("Reveal last session") { NSWorkspace.shared.activateFileViewerSelecting([path]) }
                        }
#endif
                    }.glassEffectID("dataset", in: glassNamespace).workspaceCell(.small)
                    if !mobileHost {
                    WorkspaceAction(title: "Speedometers", icon: "speedometer") { if !session.isRemote { showSpeedometers = true } }.disabled(session.isRemote).workspaceCell(.tiny)
                    WorkspaceAction(title: "Equalize dataset", icon: "square.split.2x1") { confirmEqualize = true }
                        .disabled(session.isRemote ? session.bool("host.busy", fallback: true) : projects.project(id: selectedProjectID) == nil).workspaceCell(.tiny)
                    }
                    WorkspaceAction(title: "Start recording", icon: "record.circle") {
                        startRecording()
                    }.disabled(!hasCaptureSource || session.bool("host.busy", fallback: false)).workspaceCell(.tiny)
                }
                }
                if !session.isRemote && recorder.lastSessionURL != nil {
                    WorkspacePanel(title: "Last recording", icon: "chart.bar.xaxis") { recordingDashboard }
                }
#if os(macOS)
                if !session.isRemote, let lastSession = recorder.lastSessionURL {
                    FullWidthDisclosure("Recorded input distribution") { InputFrequencyChart(directory: lastSession) }
                }
#endif

            }
        }
    }

    private var liveDashboard: some View {
        GeometryReader { viewport in
            WorkspaceSurface(accent: .red) {
                WorkspaceGlassBar {
                    Label(waiting ? "Waiting for game" : "Recording", systemImage: "record.circle")
                        .font(.headline)
                        .foregroundStyle(recording ? .red : .primary)
                    Spacer()
#if os(macOS)
                    ShortcutKeyHint(key: "§ / ±", action: waiting ? "Cancel waiting" : "Stop recording")
#endif
                }
                Text(recordingStatus).font(.callout)
                if let error = recordingError { Text(error).foregroundStyle(.red) }
                if !session.isRemote, let hotkeyError { Text(hotkeyError).foregroundStyle(.red) }
                GlassEffectContainer(spacing: 12) {
                WorkspaceMosaic(viewport: viewport.size) {
                    liveMetric("Recorded frames", displayStats.frames.formatted()).workspaceCell(.small)
                    WorkspaceAction(title: waiting ? "Cancel waiting" : "Stop recording", icon: "stop.circle", active: true) {
                        stopRecording()
                    }.workspaceCell(.tiny)
                    WorkspaceMetric(label: "FPS", value: displayStats.fpsHistory.last.map { String($0) } ?? "—").workspaceCell(.tiny)
                    WorkspaceMetric(label: "Resolution", value: session.string("record.sourceDimensions", fallback: recorder.selectedSourceDimensions)).workspaceCell(.small)
                    WorkspaceMetric(label: "Elapsed", value: "\(Int(displayStats.elapsed)) s").workspaceCell(.tiny)
                    WorkspaceMetric(label: "Size", value: ByteCountFormatter.string(fromByteCount: displayStats.bytes, countStyle: .file)).workspaceCell(.small)
                    if mobileHost {
                        WorkspaceMetric(label: "Sensor samples", value: String(displayStats.sensorSamples)).workspaceCell(.small)
                    } else {
                        WorkspaceMetric(label: "Keys", value: String(displayStats.keys)).workspaceCell(.small)
                        WorkspaceMetric(label: "Mouse moves", value: String(displayStats.moves)).workspaceCell(.small)
                        WorkspaceMetric(label: "Clicks", value: String(displayStats.clicks)).workspaceCell(.small)
                    }
                }
                WorkspaceMosaic(viewport: viewport.size) {
                    liveChart(title: "Frames per second", values: displayStats.fpsHistory).workspaceCell(.medium)
                    liveChart(title: "Input events per second", values: displayStats.eventRateHistory).workspaceCell(.medium)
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

#if os(macOS)
    static func launchEqualization(dataset: String) throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let script = root.appendingPathComponent("training/equalize_dataset.py")
        let python = root.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.fileExists(atPath: script.path) else {
            throw NSError(domain: "GameAINet", code: 1, userInfo: [NSLocalizedDescriptionKey: "Equalization script not found: " + script.path])
        }
        let task = Process()
        task.executableURL = FileManager.default.fileExists(atPath: python.path) ? python : URL(fileURLWithPath: "/usr/bin/python3")
        task.arguments = [script.path, "--dataset", dataset, "--yes"]
        task.currentDirectoryURL = root
        try task.run()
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
        if session.isRemote { return mobileHost ? "Capture cameras and synchronized device sensors on host" : "Capture gameplay and synchronized controls on host" }
#if os(macOS)
        return "Capture gameplay and synchronized controls"
#else
        return "Capture cameras and synchronized device sensors"
#endif
    }
    private var recordedInputsTitle: String {
        if session.isRemote { return mobileHost ? "Recorded sensors" : "Recorded controls" }
#if os(macOS)
        return "Recorded controls"
#else
        return "Recorded sensors"
#endif
    }
    private var hasCaptureSource: Bool {
        if session.isRemote {
            if mobileHost { return session.bool("record.hasCaptureSource", fallback: false) }
            return !session.objects("record.targets").isEmpty
        }
#if os(macOS)
        return !recorder.availableTargets.isEmpty
#else
        return !(displayConfig.mobileCameraIDs ?? []).isEmpty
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

// Explicit labels avoid platform-dependent automatic Picker label visibility.
private struct RecordingSettingsPicker<Selection: Hashable, Content: View>: View {
    let title: String
    @Binding var selection: Selection
    @ViewBuilder var content: () -> Content
    init(_ title: String, selection: Binding<Selection>, @ViewBuilder content: @escaping () -> Content) {
        self.title = title; self._selection = selection; self.content = content
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Picker(title, selection: $selection, content: content).pickerStyle(.menu).labelsHidden()
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
