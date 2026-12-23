#if os(macOS)
import AppKit
import Carbon
#endif
import Charts
import SwiftUI
import UniformTypeIdentifiers

struct PlayView: View {
#if os(macOS)
    @ObservedObject var player: PlayController
    @ObservedObject var trainer: TrainingController
    @ObservedObject var projects: ProjectStore
    @ObservedObject var recorder: Recorder
#else
    @StateObject private var player = RemotePlayDefaults()
#endif
    var session: ProjectSessionBindings = .local
    private var isPlaying: Bool { session.bool("play.running", fallback: player.running) }
    private var isStarting: Bool { session.bool("play.starting", fallback: player.starting) }
    private var isStopping: Bool { session.bool("play.stopping", fallback: player.stopping) }
    private var playbackStatus: String { session.string("play.status", fallback: player.status) }
    private var humanTakeover: Bool { session.bool("play.humanTakeover", fallback: player.humanTakeover) }
    private var activeMode: String { session.string("training.mode", fallback: modelMode) }
    private var playedKeys: [Int] { session.integers("play.activeKeys", fallback: Array(player.activeKeys)) }
    private var predictedKeys: [Int] { session.integers("play.desiredKeys", fallback: Array(player.desiredKeys)) }
    private var availableKeys: [Int] { session.integers("play.modelKeys", fallback: Array(player.modelKeys)) }
    private var pressedButtons: [Int] { session.integers("play.activeButtons", fallback: Array(player.activeButtons)) }
    private var probabilities: [String: Double] { session.numbers("play.keyProbabilities", local: player.keyProbabilities) }
    private var thresholds: [String: Double] { session.numbers("play.keyThresholds", local: player.keyThresholds) }
    private var actualSpeed: Double? { session.optionalNumber("play.speedKmh", local: player.speedKmh) }
    private var predictedSpeed: Double? { session.optionalNumber("play.predictedSpeedKmh", local: player.predictedSpeedKmh) }
    private var speedLimit: Double { session.doubleValue("play.speedLimit", fallback: player.speedLimit) }
    private func count(_ field: String, local: Int) -> Int { session.integerValue("play." + field, fallback: local) }
    private func latency(_ field: String, local: Double) -> Double { session.doubleValue("play.latency." + field, fallback: local) }
    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
#if os(macOS)
    private var projectID: String { projects.selectedProjectID }
    @State private var startHotkey: GlobalHotkey?
    @State private var stopHotkey: GlobalHotkey?
#endif
    @State private var hotkeyError: String?
    @State private var lastStartRequest = "No start request yet"
    @State private var requestingStart = false
    @Namespace private var controlGlass
    @State private var speedSessionPath = ""
    @State private var showSpeedometerSetup = false
    @State private var liveSetupFolder: URL?
    @State private var capturingSpeedometer = false
    @State private var speedSetupError = ""
    private var speedSessionConfigured: Bool {
        if session.isRemote { return session.bool("play.speedConfigured", fallback: false) }
        return !speedSessionPath.isEmpty && FileManager.default.fileExists(atPath: URL(fileURLWithPath: speedSessionPath).appendingPathComponent("speed_region.json").path)
    }
#if os(macOS)
    private var speedPreferenceKey: String { "GameAINet.play.speedSession." + projectID }
#endif

    var body: some View {
        Group {
            if isPlaying { playingDashboard } else { configurationForm }
        }
#if os(macOS)
        .sheet(isPresented: $showSpeedometerSetup, onDismiss: finishSpeedometerSetup) {
            if let folder = liveSetupFolder {
                SpeedometerView(dataset: folder, screenshot: folder.appendingPathComponent("screenshot.png"))
            } else {
            let session = URL(fileURLWithPath: speedSessionPath)
            let root = projects.project(id: projectID).map { URL(fileURLWithPath: $0.destinationPath) } ?? session
            SpeedometerView(dataset: session.path.hasPrefix(root.path + "/") ? root : session, initialSession: session)
            }
        }
        .onAppear {
            if session.isRemote { return }
            player.python = trainer.python
            restoreSpeedSession()
            chooseCheckpoint("best.pt")
            Task { await refreshProjectWindow() }
            if startHotkey == nil {
                let shortcut = GlobalHotkey(keyCode: UInt32(kVK_F1), modifiers: 0, identifier: 3) {
                    Task { @MainActor in
                        lastStartRequest = "F1 received at " + Date().formatted(date: .omitted, time: .standard)
                        await startControl()
                    }
                }
                do { try shortcut.start(); startHotkey = shortcut }
                catch { hotkeyError = "F1: " + error.localizedDescription }
            }
            if stopHotkey == nil {
                let shortcut = GlobalHotkey(keyCode: UInt32(kVK_F12), modifiers: 0, identifier: 2) {
                    Task { @MainActor in await player.stop() }
                }
                do { try shortcut.start(); stopHotkey = shortcut }
                catch { hotkeyError = "F12: " + error.localizedDescription }
            }
        }
        .onDisappear {
            // A global hotkey must not remain registered after leaving Play.
            startHotkey?.stop()
            startHotkey = nil
            stopHotkey?.stop()
            stopHotkey = nil
        }
        .onChange(of: projectID) { 
            if session.isRemote { return }
            restoreSpeedSession()
            chooseCheckpoint("best.pt")
            Task { await refreshProjectWindow() }
        }
        .onChange(of: modelMode) { 
            if session.isRemote { return }
            if !player.running { chooseCheckpoint("best.pt") }
        }
        .onChange(of: trainer.output) { 
            if session.isRemote { return }
            chooseCheckpoint("best.pt")
        }

 #endif
    }

    @State private var expandedDriving = false
    private var configurationForm: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                WorkspaceHeading(title: "Play studio", subtitle: humanTakeover ? "Human correction recording · F1 to resume · F12 to stop" : "AI playing · F12 to stop", icon: "gamecontroller", status: playbackStatus, running: isPlaying)
                GlassEffectContainer(spacing: 12) {
                    WorkspaceMosaic(viewport: viewport.size) {
                        WorkspaceSharedControls()
            WorkspaceAction(title: "Start AI", icon: "play.fill") {
                lastStartRequest = "Start AI button clicked"
                Task { await startControl(fromButton: true) }
            }.disabled(requestingStart || isStarting || isStopping || (session.isRemote && session.bool("host.busy", fallback: false))).workspaceCell(.tiny)
            WorkspacePanel(title: "", icon: "keyboard") {
                ShortcutKeyHint(key: "F1", action: "Start AI control")
                    .help("F1 starts or resumes AI control. When automatic human override is enabled, keyboard or mouse input starts a correction recording. Use Fn if required.")
                ShortcutKeyHint(key: "F12", action: "Emergency stop")
                    .help("Stops AI control. Use Fn if required.")
                Toggle("Automatic human override", isOn: session.toggle($player.automaticHumanOverride, field: "play.automaticHumanOverride"))
                if let hotkeyError { Text(hotkeyError).foregroundStyle(.red) }
            }.workspaceCell(.small)
            WorkspacePanel(title: "Speedometer OCR (optional)", icon: "slider.horizontal.3", infoTopic: "ocr", compact: true) {
                Text(session.isRemote ? session.string("play.speedSessionName", fallback: "No speedometer configured") : (speedSessionPath.isEmpty ? "No speedometer configured" : URL(fileURLWithPath: speedSessionPath).lastPathComponent))
                    .lineLimit(1).truncationMode(.middle)
                if !speedSessionPath.isEmpty && !speedSessionConfigured {
                    Label("Speedometer not configured", systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
                    Button("Configure speedometer…") { showSpeedometerSetup = true }
                }
                Button("Configure from current screenshot") { Task { await captureSpeedometerSetup() } }.disabled(capturingSpeedometer || session.isRemote)
                if !speedSetupError.isEmpty { Text(speedSetupError).font(.caption).foregroundStyle(.red) }
                HStack {
                    Button("Select session…") {
#if os(macOS)
                        let panel = NSOpenPanel()
                        panel.canChooseDirectories = true
                        panel.canChooseFiles = false
                        if let project = projects.project(id: projectID) { panel.directoryURL = URL(fileURLWithPath: project.destinationPath) }
                        if panel.runModal() == .OK, let url = panel.url {
                            speedSessionPath = url.path
                            UserDefaults.standard.set(url.path, forKey: speedPreferenceKey)
                            if !session.isRemote && !speedSessionConfigured { showSpeedometerSetup = true }
                        }
#endif
                    }.disabled(session.isRemote)
                    Button("Clear") {
#if os(macOS)
                        speedSessionPath = ""; UserDefaults.standard.set("", forKey: speedPreferenceKey)
#endif
                    }.disabled(speedSessionPath.isEmpty || session.isRemote)
                }
            }.workspaceCell(.small)
            WorkspacePanel(title: "Driving assistance", icon: "slider.horizontal.3", infoTopic: "driving-assistance", settingsColumns: true) {
                Button(expandedDriving ? "Show less" : "More settings", systemImage: expandedDriving ? "chevron.up" : "chevron.down") { withAnimation(.spring(response: 0.45, dampingFraction: 0.82)) { expandedDriving.toggle() } }.buttonStyle(.borderless)
                Toggle("Virtual speed limiter", isOn: session.toggle($player.speedLimiterEnabled, field: "play.speedLimiterEnabled"))
                if expandedDriving {
                Picker("Driving keys", selection: session.integer($player.accelerationKey, field: "play.accelerationKey")) {
                    Text("Arrow keys").tag(126)
                    Text("WASD").tag(13)
                    Text("IJKL").tag(34)
                }.onChange(of: player.accelerationKey) { if !session.isRemote { player.brakeKey = player.accelerationKey == 13 ? 1 : player.accelerationKey == 34 ? 40 : 125 } }
                Slider(value: session.number($player.speedLimit, field: "play.speedLimit"), in: 5...400, step: 5).disabled(!session.bool("play.speedLimiterEnabled", fallback: player.speedLimiterEnabled))
                Stepper(value: session.number($player.speedLimit, field: "play.speedLimit"), in: 5...400, step: 5) {
                    Text("Maximum speed: \(speedLimit, specifier: "%.0f") km/h")
                }.disabled(!session.bool("play.speedLimiterEnabled", fallback: player.speedLimiterEnabled))
                }
                Toggle("Automatic standstill recovery", isOn: session.toggle($player.recoveryEnabled, field: "play.recoveryEnabled"))
                if expandedDriving {
                Stepper(value: session.number($player.recoveryWait, field: "play.recoveryWait"), in: 1...300, step: 1) {
                    Text("Standstill duration: \(session.doubleValue("play.recoveryWait", fallback: player.recoveryWait), specifier: "%.0f") s")
                }.disabled(!session.bool("play.recoveryEnabled", fallback: player.recoveryEnabled))
                Stepper(value: session.number($player.recoveryPulse, field: "play.recoveryPulse"), in: 0.1...5, step: 0.1) {
                    Text("Acceleration pulse: \(session.doubleValue("play.recoveryPulse", fallback: player.recoveryPulse), specifier: "%.1f") s")
                }.disabled(!session.bool("play.recoveryEnabled", fallback: player.recoveryEnabled))
                }
            }.workspaceCell(expandedDriving ? .medium : .small)
            WorkspacePanel(title: "Project and model", icon: "brain.head.profile", compact: true) {
                HStack {
                    Text(session.isRemote ? session.string("play.checkpointName", fallback: "No checkpoint selected") : (player.checkpoint.isEmpty ? "No checkpoint selected" : player.checkpoint))
                        .lineLimit(1).truncationMode(.middle)
                }
                HStack {
                    Button("Best") { session.action("play.checkpoint", arguments: ["value": .text("best.pt")]) { chooseCheckpoint("best.pt") } }
                    Button("Latest") { session.action("play.checkpoint", arguments: ["value": .text("latest.pt")]) { chooseCheckpoint("latest.pt") } }
                    Button("Browse…") {
#if os(macOS)
                        let panel = NSOpenPanel()
                        panel.allowedContentTypes = [UTType(filenameExtension: "pt") ?? .data]
                        panel.canChooseDirectories = false
                        if panel.runModal() == .OK, let url = panel.url {
                            player.checkpoint = url.path
                        }
#endif
                    }.disabled(session.isRemote)
                }
            }.workspaceCell(.small)
            if activeMode == "simple" || activeMode == "mlp" {
                WorkspaceAction(title: "Unlimited inference FPS", icon: session.bool("play.unlimitedInferenceFPS", fallback: player.unlimitedInferenceFPS) ? "checkmark.circle.fill" : "circle", infoTopic: "fps") {
                    let value = !session.bool("play.unlimitedInferenceFPS", fallback: player.unlimitedInferenceFPS)
                    session.set("play.unlimitedInferenceFPS", .bool(value)) { player.unlimitedInferenceFPS = value }
                }.workspaceCell(.tiny)
            }
            WorkspacePanel(title: "Keyboard prediction", icon: "keyboard", infoTopic: "threshold", compact: true) {
                HStack {
                    Text("Confidence")
                    Slider(value: session.number($player.keyConfidenceThreshold, field: "play.keyConfidenceThreshold"), in: 0.5...0.99, step: 0.01)
                    Text(session.doubleValue("play.keyConfidenceThreshold", fallback: player.keyConfidenceThreshold).formatted(.percent.precision(.fractionLength(0))))
                        .monospacedDigit().frame(width: 48)
                }
            }.workspaceCell(.small)
            WorkspacePanel(title: "Playback status", icon: "slider.horizontal.3") {
                Text(playbackStatus).textSelection(.enabled)
                Text(lastStartRequest).font(.caption).foregroundStyle(.secondary)
                if isStarting || isStopping { ProgressView() }
            }.workspaceCell(.small)

        }
        }
        }
        }

    }

    private var playingDashboard: some View {
        GeometryReader { area in
            WorkspaceSurface {
                WorkspaceHeading(title: "Play studio", subtitle: "Run trained models and monitor gameplay", icon: "gamecontroller")
            GlassEffectContainer(spacing: 12) {
            WorkspaceMosaic(viewport: area.size) {
                WorkspaceAction(title: "Stop AI", icon: "stop.fill") {
                    session.action("play.stop") { Task { await player.stop() } }
                }.disabled(isStopping).workspaceCell(.tiny)
                if humanTakeover {
                    WorkspaceAction(title: "Resume AI", icon: "play.fill") {
                        Task { await startControl(fromButton: true) }
                    }.disabled(isStopping).workspaceCell(.tiny)
                }
                WorkspacePanel(title: "Playback statistics and diagnostics", icon: "chart.bar") {
                    HStack(alignment: .top, spacing: 20) {
                        VStack(alignment: .leading, spacing: 8) {
                            detail("Frames", String(count("capturedFrames", local: player.capturedFrames)))
                            detail("Predictions", String(count("predictions", local: player.predictions)))
                            detail("Actions sent", String(count("executedActions", local: player.executedActions)))
                            detail("Last prediction", session.string("play.predictionAge", fallback: player.predictionAge))
                            detail("Latest latency", latencyLabel(latency("latest", local: player.latestLatencyMs)))
                        }.frame(maxWidth: .infinity, alignment: .leading)
                        VStack(alignment: .leading, spacing: 8) {
                            detail("Mean latency", latencyLabel(latency("mean", local: player.meanLatencyMs)))
                            detail("Max latency", latencyLabel(latency("max", local: player.maxLatencyMs)))
                            detail("P95 latency", latencyLabel(latency("p95", local: player.p95LatencyMs)))
                            detail("Processing FPS", latency("mean", local: player.meanLatencyMs) > 0 ? String(format: "%.1f", 1000 / latency("mean", local: player.meanLatencyMs)) : "—")
                            detail("Actual FPS (5 s)", String(format: "%.1f", session.doubleValue("play.fps", fallback: player.actualInferenceFPS)))
                        }.frame(maxWidth: .infinity, alignment: .leading)
                        diagnostics.frame(maxWidth: .infinity, alignment: .leading)
                    }
                }.workspaceCell(.medium)
                if session.bool("play.captureKeyboard", fallback: player.captureConfiguration.captureKeyboard) || session.bool("play.captureMouseButtons", fallback: player.captureConfiguration.captureMouseButtons) { WorkspacePanel(title: "Executed controls", icon: "keyboard", compact: true) { liveKeyboardPanel }.workspaceCell(.small) }
                if !session.isRemote && player.captureConfiguration.captureMouseMovement { mouseTrajectoryPanel.workspaceCell(.large) }
                WorkspacePanel(title: "Driving telemetry", icon: "speedometer", edgeToEdge: true) {
                    GeometryReader { geo in
                    let detailsWidth = max(1, geo.size.width * 0.40)
                    HStack(spacing: 4) {
                        DrivingSpeedDial(speed: actualSpeed, limit: session.bool("play.speedLimiterEnabled", fallback: player.speedLimiterEnabled) ? speedLimit : nil)
                            .frame(width: max(1, geo.size.width - detailsWidth - 4), height: geo.size.height)
                        VStack(alignment: .leading, spacing: 8) {
                            if let predicted = predictedSpeed {
                                 Text("AI estimate: \(predicted, specifier: "%.0f") km/h").font(.caption).monospacedDigit()
                             }
                             Text(session.isRemote ? session.string("play.speedStatus", fallback: "") : (!speedSessionConfigured ? "No speedometer configured" : player.speedStatus))
                                .font(.caption).foregroundStyle(.secondary)
                                .lineLimit(3, reservesSpace: true)
                                .frame(maxWidth: .infinity, alignment: .leading)
                            if !speedSessionConfigured {
                                Button("Configure speedometer…") { Task { await captureSpeedometerSetup() } }.disabled(capturingSpeedometer || session.isRemote)
                                if !speedSetupError.isEmpty { Text(speedSetupError).font(.caption).foregroundStyle(.red) }
                            }
                            if session.bool("play.speedLimiterEnabled", fallback: player.speedLimiterEnabled) && speedLimit > 0 {
                                ZStack {
                                    Circle().fill(Color.white)
                                    Circle().strokeBorder(Color.red, lineWidth: 7)
                                    Text(speedLimit, format: .number.precision(.fractionLength(0)))
                                        .font(.system(size: 27, weight: .bold)).monospacedDigit()
                                        .foregroundStyle(Color.black)
                                }
                                .frame(width: 68, height: 68)
                                .accessibilityLabel("Speed limit")
                                .accessibilityValue("\(player.speedLimit, specifier: "%.0f") kilometers per hour")
                            } else {
                                Text("Limiter off").foregroundStyle(.secondary)
                            }
                        }
                        .frame(width: detailsWidth, height: geo.size.height, alignment: .topLeading)
                    }
                    }
                }.workspaceCell(.medium)
                WorkspacePanel(title: "Live keyboard predictions", icon: "keyboard") { keyboardInspector }.workspaceCell(.keyboard(count: availableKeys.count))
                WorkspacePanel(title: "Scheduled actions", icon: "slider.horizontal.3") { scheduledActions }.workspaceCell(.small)
            }
            }
            }
        }
    }

    private var liveKeyboardPanel: some View {
        VStack(alignment: .leading, spacing: 5) {
            if session.bool("play.captureKeyboard", fallback: player.captureConfiguration.captureKeyboard) {
                Text("\(playedKeys.count) keys held").font(.caption).foregroundStyle(.secondary)
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 42), spacing: 4)], alignment: .leading, spacing: 4) {
                        ForEach(playedKeys.sorted(), id: \.self) { code in
                            VStack(spacing: 2) {
                                Text(keyLabel(code)).font(.caption.weight(.semibold))
                                if let confidence = player.heldKeyConfidence[code] {
                                    Text(confidenceLabel(confidence)).font(.caption2.monospacedDigit())
                                }
                            }.frame(maxWidth: .infinity, minHeight: 30)
                                .foregroundStyle(Color.white)
                                .background(Color.teal, in: .rect(cornerRadius: 6))
                        }
                    }
                    if playedKeys.isEmpty { Text("No keys held").font(.caption).foregroundStyle(.secondary) }
                }
            }
            if session.bool("play.captureMouseButtons", fallback: player.captureConfiguration.captureMouseButtons) {
                HStack(spacing: 4) {
                    ForEach([0, 1, 2], id: \.self) { button in
                        Text(["Left", "Right", "Middle"][button])
                            .font(.caption2).padding(4)
                            .background(pressedButtons.contains(button) ? Color.teal.opacity(0.3) : Color.secondary.opacity(0.10), in: Capsule())
                    }
                }
            }
        }
    }

    private var mouseTrajectoryPanel: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Executed mouse trajectory", systemImage: "cursorarrow.motionlines").font(.headline)
            Text("Relative movement · last 15 seconds · older segments fade").font(.caption).foregroundStyle(.secondary)
            TimelineView(.animation(minimumInterval: 1.0 / 30)) { _ in
                let now = ProcessInfo.processInfo.systemUptime
                let samples = player.mouseSamples.filter { now - $0.timestamp < 15 }
                Canvas { context, size in
                    var points = [CGPoint.zero]
                    for sample in samples where sample.dx.isFinite && sample.dy.isFinite {
                        let last = points.last ?? .zero
                        points.append(CGPoint(x: last.x + sample.dx, y: last.y + sample.dy))
                    }
                    guard points.count == samples.count + 1, !samples.isEmpty else { return }
                    let minX = points.map(\.x).min() ?? 0
                    let maxX = points.map(\.x).max() ?? 0
                    let minY = points.map(\.y).min() ?? 0
                    let maxY = points.map(\.y).max() ?? 0
                    let scale = min(max(1, size.width - 32) / max(0.1, maxX - minX), max(1, size.height - 32) / max(0.1, maxY - minY))
                    func project(_ p: CGPoint) -> CGPoint {
                        CGPoint(x: size.width / 2 + (p.x - (minX + maxX) / 2) * scale,
                                y: size.height / 2 + (p.y - (minY + maxY) / 2) * scale)
                    }
                    for i in samples.indices {
                        let alpha = max(0, min(1, 1 - (now - samples[i].timestamp) / 15))
                        var path = Path()
                        path.move(to: project(points[i]))
                        path.addLine(to: project(points[i + 1]))
                        context.stroke(path, with: .color(Color.teal.opacity(alpha)), style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                    }
                }
                .overlay { if samples.isEmpty { Text("No recent mouse movement").foregroundStyle(.secondary) } }
            }.frame(height: 240).background(Color.secondary.opacity(0.05), in: RoundedRectangle(cornerRadius: 14))
        }.padding(16).glassEffect(in: .rect(cornerRadius: 24))
    }

    private func latencyLabel(_ ms: Double) -> String {
        ms > 0 ? String(format: "%.1f ms", ms) : "—"
    }

    private func detail(_ label: String, _ value: String) -> some View {
        HStack(spacing: 8) {
            Text(label).foregroundStyle(.secondary)
            Spacer(minLength: 4)
            Text(value).lineLimit(1).minimumScaleFactor(0.6)
        }.font(.callout)
    }

    private var diagnostics: some View {
        VStack(alignment: .leading, spacing: 9) {
            detail("Game focus", session.string("play.focusState", fallback: player.focusState))
            detail("Inference", session.string("play.inferenceState", fallback: player.inferenceState))
            detail("Stuck detection", session.string("play.stuckStatus", fallback: player.stuckStatus))
            detail("Recovery movements", String(count("recoveryActions", local: player.recoveryActions)))
            detail("Blocked by focus", String(count("suppressedActions", local: player.suppressedActions)))
            detail("Cancelled actions", String(count("cancelledActions", local: player.cancelledActions)))
            detail("Duplicate actions", String(count("duplicateActions", local: player.duplicateActions)))
            detail("Last action", session.string("play.lastExecuted", fallback: player.lastExecuted))
            if session.bool("play.captureKeyboard", fallback: player.captureConfiguration.captureKeyboard) {
                detail("Keys held", playedKeys.map { keyLabel($0) }.joined(separator: ", "))
            }
            if session.bool("play.captureMouseButtons", fallback: player.captureConfiguration.captureMouseButtons) {
                detail("Mouse buttons", pressedButtons.map { String($0) }.joined(separator: ", "))
            }
            if session.bool("play.captureMouseMovement", fallback: player.captureConfiguration.captureMouseMovement) {
                detail("Mouse prediction", session.string("play.mousePredictionStatus", fallback: player.mousePredictionStatus))
            }
            Spacer(minLength: 0)
        }
    }

    private var keyboardInspector: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Click a key to send a 250 ms test press to the game. AI predictions remain visible.")
                .font(.caption).foregroundStyle(.secondary)
            Toggle("Adaptive threshold", isOn: session.toggle($player.dynamicThresholdEnabled, field: "play.dynamicThresholdEnabled"))
            Text("Current global threshold: \(session.doubleValue("play.predictionThreshold", fallback: player.predictionThreshold).formatted(.percent.precision(.fractionLength(1))))").font(.caption.monospacedDigit())
            if let idle = session.optionalNumber("play.noKeyProbability", local: player.noKeyProbability) {
                Text("No action: \(idle.formatted(.percent.precision(.fractionLength(1))))").font(.caption)
            }
            if availableKeys.isEmpty {
                Text("Waiting for model keyboard vocabulary…").foregroundStyle(.secondary)
            }
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 110))], spacing: 8) {
                    ForEach(availableKeys.sorted(), id: \.self) { key in
                        let probability = probabilities[String(key)]
                        let threshold = session.bool("play.dynamicThresholdEnabled", fallback: player.dynamicThresholdEnabled) ? session.doubleValue("play.predictionThreshold", fallback: player.predictionThreshold) : (thresholds[String(key)] ?? session.doubleValue("play.keyConfidenceThreshold", fallback: player.keyConfidenceThreshold))
                        let held = playedKeys.contains(key)
                        let desired = predictedKeys.contains(key)
                        Button { session.action("play.testKey", arguments: ["key": .integer(key)]) { player.testKey(key) } } label: {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(keyLabel(key)).font(.headline)
                                    Spacer()
                                    Text(probability.map { $0.formatted(.percent.precision(.fractionLength(1))) } ?? "—").monospacedDigit()
                                }
                                GeometryReader { geo in
                                    let p = min(1, max(0, probability ?? 0))
                                    let t = min(1, max(0, threshold))
                                    ZStack(alignment: .leading) {
                                        Capsule().fill(Color.secondary.opacity(0.20))
                                        Capsule().fill(Color.accentColor).frame(width: geo.size.width * p)
                                        Rectangle().fill(Color.red).frame(width: 2, height: geo.size.height)
                                            .offset(x: max(0, min(geo.size.width - 2, geo.size.width * t - 1)))
                                    }
                                }.frame(height: 9)
                                    .accessibilityLabel("Prediction confidence and threshold")
                                    .accessibilityValue("Confidence " + (probability?.formatted(.percent) ?? "unknown") + ", threshold " + threshold.formatted(.percent))
                                Text(held ? "Held" : desired ? "AI selected" : "Idle").font(.caption2)
                                Text("Threshold \(threshold.formatted(.percent.precision(.fractionLength(0))))").font(.caption2)
                            }.padding(5)
                        }.buttonStyle(.glass).tint(held ? .green : desired ? .blue : .gray)
                    }
                }
            }
            Text(session.isRemote ? "Test actions execute on the host." : player.manualTestStatus).font(.caption)
            if activeMode == "vision" {
                Text("Advanced Vision: estimated key-down event scores, not held-state probabilities.").font(.caption2).foregroundStyle(.secondary)
            }
        }
    }

    private var scheduledActions: some View {
        let transitioningKeys = Set(player.plannedActions.compactMap { $0.kind == "key" ? $0.code : nil })
        let sustainedKeys = player.activeKeys.filter { player.desiredKeys.contains($0) && !transitioningKeys.contains($0) }
        return VStack(alignment: .leading, spacing: 4) {
            Text("\(player.plannedActions.count) pending · \(sustainedKeys.count) held").font(.caption).foregroundStyle(.secondary)
            if player.plannedActions.isEmpty && sustainedKeys.isEmpty {
                Text("No actions scheduled").font(.caption).foregroundStyle(.secondary)
            } else {
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 92), spacing: 4)], alignment: .leading, spacing: 4) {
                        ForEach(sustainedKeys, id: \.self) { key in
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Continuous").font(.caption2).foregroundStyle(.secondary)
                                Text(keyLabel(key) + " pressed").font(.caption2.weight(.medium))
                            }.frame(maxWidth: .infinity, alignment: .leading)
                                .padding(4)
                                .background(Color.green.opacity(0.12), in: .rect(cornerRadius: 5))
                        }
                        ForEach(Array(player.plannedActions.enumerated()), id: \.offset) { entry in
                            VStack(alignment: .leading, spacing: 2) {
                                Text(String(format: "+%.2f s", entry.element.delay)).font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                                Text(actionLabel(entry.element)).font(.caption2.weight(.medium)).lineLimit(1).minimumScaleFactor(0.7)
                            }.frame(maxWidth: .infinity, alignment: .leading)
                                .padding(4)
                                .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 5))
                                .help(actionLabel(entry.element))
                        }
                    }
                }
            }
        }
    }

 #if os(macOS)
    private func captureSpeedometerSetup() async {
        guard !capturingSpeedometer else { return }
        capturingSpeedometer = true; speedSetupError = ""
        defer { capturingSpeedometer = false }
        do {
            let data = try await player.captureSpeedometerScreenshot(targetID: recorder.selectedTargetID, settings: recorder.configuration)
            let base = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            let folder = base.appendingPathComponent("GameAINet/PlaySpeedometer/\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try data.write(to: folder.appendingPathComponent("screenshot.png"), options: .atomic)
            liveSetupFolder = folder
            showSpeedometerSetup = true
        } catch { speedSetupError = error.localizedDescription }
    }

    private func finishSpeedometerSetup() {
        if let folder = liveSetupFolder {
            if FileManager.default.fileExists(atPath: folder.appendingPathComponent("speed_region.json").path) {
                speedSessionPath = folder.path
                UserDefaults.standard.set(folder.path, forKey: speedPreferenceKey)
            } else { try? FileManager.default.removeItem(at: folder) }
            liveSetupFolder = nil
        }
        player.speedSession = speedSessionConfigured ? URL(fileURLWithPath: speedSessionPath) : nil
    }

    private func restoreSpeedSession() {
        speedSessionPath = UserDefaults.standard.string(forKey: speedPreferenceKey) ?? ""
        guard UserDefaults.standard.object(forKey: speedPreferenceKey) == nil,
              let root = projects.project(id: projectID)?.destinationPath,
              let files = FileManager.default.enumerator(at: URL(fileURLWithPath: root), includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { return }
        var configs: [URL] = []
        for case let url as URL in files where url.lastPathComponent == "speed_region.json" {
            configs.append(url)
        }
        // Automatically reuse a configuration only if all candidates are identical.
        if let first = configs.first, let data = try? Data(contentsOf: first),
           configs.allSatisfy({ (try? Data(contentsOf: $0)) == data }) {
            speedSessionPath = first.deletingLastPathComponent().path
        }
    }

    private func startControl(fromButton: Bool = false) async {
        if session.isRemote { session.action(isPlaying && session.bool("play.humanTakeover", fallback: false) ? "play.resume" : "play.start") {}; return }
        if player.running && player.humanTakeover {
            if fromButton { player.activateGame() }
            player.resumeAfterTakeover(); return
        }
        guard !requestingStart, !player.starting, !player.stopping else {
            lastStartRequest = "Start ignored: previous startup or cleanup still in progress"
            return
        }
        guard !player.running else { return }
        requestingStart = true
        defer { requestingStart = false }
        player.correctionDestination = projects.project(id: projectID).map { URL(fileURLWithPath: $0.destinationPath) }
        if !speedSessionPath.isEmpty && !FileManager.default.fileExists(atPath: URL(fileURLWithPath: speedSessionPath).appendingPathComponent("speed_region.json").path) {
            lastStartRequest = "Selected session has no speed_region.json. Configure its speedometer first or clear the selection."
            showSpeedometerSetup = true
            return
        }
        // Driving assistance remains inactive until a valid OCR reading is available.
        player.speedSession = speedSessionPath.isEmpty ? nil : URL(fileURLWithPath: speedSessionPath)
        player.python = trainer.python
        if player.checkpoint.isEmpty { chooseCheckpoint("best.pt") }
        player.singleFramePlayback = modelMode == "simple" || modelMode == "mlp"
        player.captureConfiguration = recorder.configuration
        if recorder.configuration.area == .window {
            guard await player.prepareGame(projectID: projectID, selectedID: recorder.selectedTargetID) else {
                lastStartRequest = player.status
                return
            }
        } else {
            player.selectedTargetID = recorder.selectedTargetID
        }
        await player.start(activateSelectedGame: fromButton)
    }

    private func projectID(for target: CaptureTarget) -> String {
        "window-app:" + (target.name.components(separatedBy: " — ").first ?? target.name)
    }

    private func refreshProjectWindow() async {
        await player.refresh()
    }

#else
    private func captureSpeedometerSetup() async {}
    private func startControl(fromButton: Bool = false) async {
        session.action(isPlaying && humanTakeover ? "play.resume" : "play.start") {}
    }
#endif
    private func keyLabel(_ code: Int) -> String {
        let known: [Int: String] = [0:"A",1:"S",2:"D",13:"W",49:"Space",123:"Left",124:"Right",125:"Down",126:"Up"]
        return known[code] ?? "Key \(code)"
    }

    private func confidenceLabel(_ value: Double?) -> String {
        guard let value, value.isFinite else { return " (confidence unavailable)" }
        return String(format: " (%.0f%%)", min(1, max(0, value)) * 100)
    }

    private func actionLabel(_ action: PlayAction) -> String {
        switch action.kind {
        case "key":
            return "\(keyLabel(action.code ?? -1)) \((action.down ?? false) ? "down" : "up")\(confidenceLabel(action.confidence))"
        case "button":
            return "Mouse button \(action.code ?? -1) \((action.down ?? false) ? "down" : "up")"
        case "move":
            return String(format: "Mouse dx %.4f, dy %.4f", action.dx ?? 0, action.dy ?? 0)
        default:
            return action.kind
        }
    }

#if os(macOS)
    private func chooseCheckpoint(_ name: String) {
        let folder = projects.project(id: projectID)?.checkpointPath ?? ""
        guard !folder.isEmpty else {
            player.checkpoint = ""
            return
        }
        let filename = modelMode == "simple" ? "simple/" + name : (modelMode == "mlp" ? "mlp/" + name : "advanced/" + name)
        let candidate = URL(fileURLWithPath: folder).appendingPathComponent(filename).path
        let legacy = URL(fileURLWithPath: folder).appendingPathComponent(name).path
        player.checkpoint = modelMode == "vision" && !FileManager.default.fileExists(atPath: candidate) && FileManager.default.fileExists(atPath: legacy) ? legacy : candidate
    }
#else
    private func chooseCheckpoint(_ name: String) {}
#endif
}

private struct DrivingSpeedDial: View {
    let speed: Double?
    let limit: Double?
    var isLimit = false
    @State private var displayedSpeed: Double?
    @State private var lastValidReading: Date?
    @State private var lastDisplayUpdate: Date?
    private var maximum: Double {
        max(160, ceil(max(displayedSpeed ?? 0, limit ?? 0) / 40) * 40)
    }
    private func angle(_ value: Double) -> Double {
        (-135 + 270 * min(1, max(0, value / maximum))) * .pi / 180
    }
    private func accept(_ value: Double?) {
        guard let value, value.isFinite, value >= 0 else { return }
        let now = Date()
        lastValidReading = now
        if lastDisplayUpdate.map({ now.timeIntervalSince($0) >= 0.25 }) ?? true {
            displayedSpeed = value
            lastDisplayUpdate = now
        }
    }
    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.25)) { timeline in
            let fresh = lastValidReading.map { timeline.date.timeIntervalSince($0) < 2 } ?? false
            let value = fresh ? displayedSpeed : nil
            GeometryReader { geo in
                let d = min(geo.size.width, geo.size.height) * 0.90
                let center = CGPoint(x: geo.size.width / 2, y: geo.size.height / 2)
                Canvas { context, _ in
                    func point(_ angle: Double, _ radius: CGFloat) -> CGPoint {
                        CGPoint(x: center.x + sin(angle) * radius, y: center.y - cos(angle) * radius)
                    }
                    let face = CGRect(x: center.x-d/2, y: center.y-d/2, width: d, height: d)
                    context.fill(Path(ellipseIn: face), with: .color(Color.secondary.opacity(0.10)))
                    for i in 0...40 {
                        let a = angle(maximum * Double(i) / 40)
                        var tick = Path()
                        tick.move(to: point(a, d * 0.45))
                        tick.addLine(to: point(a, d * (i % 5 == 0 ? 0.38 : 0.42)))
                        context.stroke(tick, with: .color(.secondary), lineWidth: i % 5 == 0 ? 2 : 1)
                    }
                    for i in 0...4 {
                        let v = maximum * Double(i) / 4
                        context.draw(Text(String(Int(v))).font(.system(size: max(8, d * 0.075), design: .monospaced)), at: point(angle(v), d * 0.30))
                    }
                    if let limit, limit.isFinite {
                        var marker = Path()
                        marker.move(to: point(angle(limit), d * 0.39))
                        marker.addLine(to: point(angle(limit), d * 0.47))
                        context.stroke(marker, with: .color(.red), lineWidth: 3)
                    }
                    if let value {
                        var needle = Path()
                        needle.move(to: center)
                        needle.addLine(to: point(angle(value), d * 0.36))
                        context.stroke(needle, with: .color(.teal), style: StrokeStyle(lineWidth: 3, lineCap: .round))
                    }
                    context.fill(Path(ellipseIn: CGRect(x: center.x-3, y: center.y-3, width: 6, height: 6)), with: .color(.secondary))
                    context.draw(Text(value.map { String(format: "%.0f", $0) } ?? "—").font(.system(size: d * 0.17, weight: .semibold, design: .rounded)), at: CGPoint(x: center.x, y: center.y+d*0.23))
                    context.draw(Text("km/h").font(.system(size: max(8, d*0.07))).foregroundStyle(.secondary), at: CGPoint(x: center.x, y: center.y+d*0.35))
                }
            }
        }
        .onAppear { accept(speed) }
        .onChange(of: speed) { _, value in accept(value) }
        .accessibilityLabel("Current speed")
        .accessibilityValue(speed.map { String(format: "%.1f kilometers per hour", $0) } ?? "Unknown")
    }
}

#if os(iOS)
// Inert defaults for shared presentation only. All remote writes go through ProjectSessionBindings.
private final class RemotePlayDefaults: ObservableObject {
    @Published var automaticHumanOverride = false
    @Published var speedLimiterEnabled = false
    @Published var recoveryEnabled = false
    @Published var unlimitedInferenceFPS = false
    @Published var dynamicThresholdEnabled = false
    @Published var accelerationKey = 126
    @Published var brakeKey = 125
    @Published var speedLimit = 50.0
    @Published var recoveryWait = 15.0
    @Published var recoveryPulse = 0.5
    @Published var keyConfidenceThreshold = 0.7
    let running = false, starting = false, stopping = false, humanTakeover = false
    let status = "", checkpoint = "", speedStatus = "", focusState = "", inferenceState = "", stuckStatus = "", lastExecuted = "", predictionAge = "", mousePredictionStatus = "", manualTestStatus = ""
    let activeKeys: [Int] = [], desiredKeys: [Int] = [], modelKeys: [Int] = [], activeButtons: [Int] = []
    let keyProbabilities: [String: Double] = [:], keyThresholds: [String: Double] = [:]
    let heldKeyConfidence: [Int: Double] = [:]
    let speedKmh: Double? = nil, predictedSpeedKmh: Double? = nil, noKeyProbability: Double? = nil
    let capturedFrames = 0, predictions = 0, executedActions = 0, recoveryActions = 0, suppressedActions = 0, cancelledActions = 0, duplicateActions = 0
    let latestLatencyMs = 0.0, meanLatencyMs = 0.0, maxLatencyMs = 0.0, p95LatencyMs = 0.0, actualInferenceFPS = 0.0, predictionThreshold = 0.7
    let captureConfiguration = RecorderConfiguration()
    let plannedActions: [PlayAction] = []
    let mouseSamples: [RemotePlayMouseSample] = []
    func stop() async {}
    func testKey(_ key: Int) {}
}
private struct PlayAction {
    let kind: String
    let confidence: Double?
    let code: Int?
    let down: Bool?
    let delay: Double
    let dx: Double?
    let dy: Double?
}
private struct RemotePlayMouseSample {
    let timestamp: Double
    let dx: Double
    let dy: Double
}
#endif
