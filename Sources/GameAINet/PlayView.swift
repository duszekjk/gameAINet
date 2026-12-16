import AppKit
import Carbon
import Charts
import SwiftUI
import UniformTypeIdentifiers

struct PlayView: View {
    @ObservedObject var player: PlayController
    @ObservedObject var trainer: TrainingController
    @ObservedObject var projects: ProjectStore
    @ObservedObject var recorder: Recorder
    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
    private var projectID: String { projects.selectedProjectID }
    @State private var startHotkey: GlobalHotkey?
    @State private var stopHotkey: GlobalHotkey?
    @State private var hotkeyError: String?
    @State private var lastStartRequest = "No start request yet"
    @State private var requestingStart = false
    @State private var showAllScheduledActions = false
    @Namespace private var controlGlass
    @State private var speedSessionPath = ""
    private var speedPreferenceKey: String { "GameAINet.play.speedSession." + projectID }

    var body: some View {
        Group {
            if player.running { playingDashboard } else { configurationForm }
        }
        .onAppear {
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
        .onChange(of: projectID) { _ in
            restoreSpeedSession()
            chooseCheckpoint("best.pt")
            Task { await refreshProjectWindow() }
        }
        .onChange(of: modelMode) { _ in
            if !player.running { chooseCheckpoint("best.pt") }
        }
        .onChange(of: trainer.output) { _ in
            chooseCheckpoint("best.pt")
        }

    }

    private var configurationForm: some View {
        Form {
            DisclosureGroup("Speedometer OCR (optional, YOLO + MLP)") {
                    HStack { EducationInfoButton(topic: "ocr"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                Text("Select a configured recording session from the current game. Its speedometer region is used for live OCR.")
                    .font(.caption).foregroundStyle(.secondary)
                HStack {
                    Text(speedSessionPath.isEmpty ? "No speedometer configured" : URL(fileURLWithPath: speedSessionPath).lastPathComponent)
                        .lineLimit(1)
                    Spacer()
                    Button("Select session…") {
                        let panel = NSOpenPanel()
                        panel.canChooseDirectories = true
                        panel.canChooseFiles = false
                        if let project = projects.project(id: projectID) { panel.directoryURL = URL(fileURLWithPath: project.destinationPath) }
                        if panel.runModal() == .OK, let url = panel.url {
                            speedSessionPath = url.path
                            UserDefaults.standard.set(url.path, forKey: speedPreferenceKey)
                        }
                    }
                    Button("Clear") { speedSessionPath = ""; UserDefaults.standard.set("", forKey: speedPreferenceKey) }.disabled(speedSessionPath.isEmpty)
                }
            }
            Section("Driving assistance (YOLO + MLP)") {
                Toggle("Virtual speed limiter", isOn: $player.speedLimiterEnabled)
                HStack(spacing: 24) {
                    DrivingSpeedDial(speed: player.speedLimit, limit: player.speedLimit, isLimit: true)
                        .frame(width: 210, height: 210)
                    VStack(alignment: .leading, spacing: 12) {
                    Text("Maximum speed").font(.headline)
                    Slider(value: $player.speedLimit, in: 5...400, step: 5)
                    Stepper(value: $player.speedLimit, in: 5...400, step: 5) {
                    Text("Maximum speed: \(player.speedLimit, specifier: "%.0f") km/h")
                }
                    }
                }.disabled(!player.speedLimiterEnabled)
                Toggle("Automatic standstill recovery", isOn: $player.recoveryEnabled)
                Stepper(value: $player.recoveryWait, in: 1...300, step: 1) {
                    Text("Standstill duration: \(player.recoveryWait, specifier: "%.0f") s")
                }.disabled(!player.recoveryEnabled)
                Stepper(value: $player.recoveryPulse, in: 0.1...5, step: 0.1) {
                    Text("Acceleration pulse: \(player.recoveryPulse, specifier: "%.1f") s")
                }.disabled(!player.recoveryEnabled)
                Text("Requires valid live speedometer OCR. Settings apply when playback starts. Recovery timing follows inference ticks.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Project and model") {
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
            if modelMode == "simple" || modelMode == "mlp" {
                DisclosureGroup("Inference frame rate") {
                    HStack { EducationInfoButton(topic: "fps"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    Toggle("Unlimited inference FPS", isOn: $player.unlimitedInferenceFPS)
                    Text("Process the next available frame immediately after prediction. Recording and correction recording retain their configured FPS.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            DisclosureGroup("Keyboard prediction") {
                HStack {
                    EducationLabel(title: "Minimum event confidence", topic: "threshold")
                    Slider(value: $player.keyConfidenceThreshold, in: 0.5...0.99, step: 0.01)
                    Text(player.keyConfidenceThreshold.formatted(.percent.precision(.fractionLength(0))))
                        .monospacedDigit().frame(width: 48)
                }
                Text("Multiple confident key transitions can occur in the same prediction tick. Applies on next play session.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Playback status") {
                Text(player.status).textSelection(.enabled)
                Text(lastStartRequest).font(.caption).foregroundStyle(.secondary)
                if player.starting || player.stopping { ProgressView() }
            }
            DisclosureGroup("Live AI diagnostics") {
                LabeledContent("Capture frames", value: String(player.capturedFrames))
                LabeledContent("Predictions", value: String(player.predictions))
                LabeledContent("Last prediction", value: player.predictionAge)
                LabeledContent("Stuck detection", value: player.stuckStatus)
                LabeledContent("Recovery movements", value: String(player.recoveryActions))
                LabeledContent("Inference", value: player.inferenceState)
                LabeledContent("Game focus", value: player.focusState)
                LabeledContent("Actions sent", value: String(player.executedActions))
                LabeledContent("Blocked by focus", value: String(player.suppressedActions))
                LabeledContent("Pending actions cancelled", value: String(player.cancelledActions))
                LabeledContent("Already held/released", value: String(player.duplicateActions))
                LabeledContent("Last action sent", value: player.lastExecuted)
                HStack {
                    Text("Keys held")
                    Spacer()
                    Text(player.activeKeys.isEmpty ? "None" : player.activeKeys.map { keyLabel($0) + confidenceLabel(player.heldKeyConfidence[$0]) }.joined(separator: ", "))
                        .monospacedDigit()
                }
                HStack {
                    Text("Mouse buttons held")
                    Spacer()
                    Text(player.activeButtons.isEmpty ? "None" : player.activeButtons.map { "Button \($0)" + confidenceLabel(player.heldButtonConfidence[$0]) }.joined(separator: ", "))
                }
                Text("Newest prediction — scheduled actions").font(.headline)
                if player.plannedActions.isEmpty {
                    Text("No predicted actions. This can mean an END prediction or no inference result yet.")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(Array(player.plannedActions.prefix(5).enumerated()), id: \.offset) { entry in
                        HStack {
                            Text(String(format: "+%.2f s", entry.element.delay))
                                .monospacedDigit()
                            Spacer()
                            Text(actionLabel(entry.element))
                        }.font(.caption)
                    }
                    if player.plannedActions.count > 5 {
                        Text("+\(player.plannedActions.count-5) additional planned actions")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                Text("Mouse model output: " + player.mousePredictionStatus)
                    .font(.caption).foregroundStyle(.secondary)
                Text("Executed mouse movement — normalized dx/dy").font(.headline)
                if player.mouseSamples.isEmpty {
                    Text("No mouse movement sent yet.").foregroundStyle(.secondary)
                } else {
                    Chart {
                        ForEach(player.mouseSamples) { sample in
                            LineMark(x: .value("Action", sample.id),
                                     y: .value("Delta", sample.dx))
                                .foregroundStyle(by: .value("Axis", "X"))
                            LineMark(x: .value("Action", sample.id),
                                     y: .value("Delta", sample.dy))
                                .foregroundStyle(by: .value("Axis", "Y"))
                        }
                    }
                    .chartForegroundStyleScale(["X": Color.blue, "Y": Color.orange])
                    .chartXAxisLabel("Executed action index")
                    .chartYAxisLabel("Normalized displacement")
                    .chartLegend(position: .bottom, alignment: .leading)
                    .frame(height: 180)
                }
                Text("The chart shows movements actually posted to macOS, not merely predicted. If predictions rise but actions sent stays unchanged, inspect the planned actions, delays and game-focus status.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Control") {
                Text(player.status)
                HStack(spacing: 12) {
                    if player.running {
                        Button("Stop AI control") { Task { await player.stop() } }
                            .buttonStyle(.glassProminent)
                            .tint(.red)
                    } else {
                        Button("Start AI control") { Task { await startControl() } }
                            .buttonStyle(.glassProminent)
                    }
                    Text("Start: F1 · Emergency stop: F12 (Fn if needed)")
                        .font(.callout)
                        .fontWeight(.semibold)
                    Spacer()
                }
                Text("F1 starts or resumes AI control. Physical keyboard or mouse input starts a correction recording; F12 stops.")
                    .font(.caption).foregroundStyle(.secondary)
                if let hotkeyError { Text(hotkeyError).foregroundStyle(.red) }
            }
        }
        .formStyle(.grouped)
    }

    private var playingDashboard: some View {
        GeometryReader { area in
            let wide = area.size.width >= 760
            let compact = area.size.height < 600
            ScrollView {
            VStack(spacing: compact ? 6 : 12) {
                HStack {
                    Label(player.humanTakeover ? "Human correction recording" : "AI playing",
                          systemImage: player.humanTakeover ? "record.circle" : "gamecontroller.fill")
                        .font(.title2.bold())
                    Text(player.status).lineLimit(1).foregroundStyle(.secondary)
                    Spacer()
                    GlassEffectContainer(spacing: 12) {
                        HStack {
                            if player.humanTakeover {
                                Button("Resume AI · F1", systemImage: "play.fill") { player.resumeAfterTakeover() }
                                    .buttonStyle(.glassProminent)
                                    .glassEffectID("resume", in: controlGlass)
                            }
                            Button("Stop · F12", systemImage: "stop.fill") { Task { await player.stop() } }
                                .buttonStyle(.glassProminent).tint(.red)
                                .glassEffectID("stop", in: controlGlass)
                        }
                    }
                    .animation(.smooth, value: player.humanTakeover)
                }
                HStack(spacing: 8) {
                    metric("Frames", String(player.capturedFrames))
                    metric("Predictions", String(player.predictions))
                    metric("Actions sent", String(player.executedActions))
                    metric("Last prediction", player.predictionAge)

                }
                VStack(spacing: 4) {
                    HStack(spacing: 8) {
                        metric("Latest latency", latencyLabel(player.latestLatencyMs))
                        metric("Mean latency", latencyLabel(player.meanLatencyMs))
                        metric("Max latency", latencyLabel(player.maxLatencyMs))
                        metric("P95 latency", latencyLabel(player.p95LatencyMs))
                    }
                    HStack(spacing: 8) {
                        metric("Processing FPS", player.meanLatencyMs > 0 ? String(format: "%.1f", 1000 / player.meanLatencyMs) : "—")
                        metric("Actual FPS (5 s)", String(format: "%.1f", player.actualInferenceFPS))
                    }
                }
                liveKeyboardPanel
                if modelMode == "mlp" {
                    HStack(spacing: 24) {
                        DrivingSpeedDial(speed: player.speedKmh, limit: player.speedLimiterEnabled ? player.speedLimit : nil)
                            .frame(width: wide ? 300 : 220, height: wide ? 300 : 220)
                        VStack(alignment: .leading, spacing: 8) {
                            Label("Driving telemetry", systemImage: "speedometer").font(.headline)
                            Text(player.speedStatus).foregroundStyle(.secondary)
                            Text(player.speedLimiterEnabled ? "Limit: \(player.speedLimit, specifier: "%.0f") km/h" : "Limiter off")
                                .font(.title3.monospacedDigit())
                        }
                        Spacer()
                    }
                    .padding(20)
                    .background(.quaternary, in: RoundedRectangle(cornerRadius: 28))
                }
                if wide {
                    HStack(alignment: .top, spacing: 12) {
                        diagnostics.frame(maxWidth: .infinity, minHeight: 340)
                        scheduledActions.frame(maxWidth: .infinity, minHeight: 340)
                    }
                } else {
                    diagnostics.frame(maxWidth: .infinity, maxHeight: .infinity)
                    scheduledActions.frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .padding(compact ? 7 : 14)
            .frame(maxWidth: .infinity)
            }
        }
    }

    private var liveKeyboardPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Executed controls", systemImage: "keyboard").font(.headline)
                Spacer()
                Text("\(player.activeKeys.count) keys held").font(.caption).foregroundStyle(.secondary)
            }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 64), spacing: 8)], alignment: .leading, spacing: 8) {
                ForEach(Array(Set([13, 0, 1, 2, 126, 123, 125, 124, 49] + Array(player.activeKeys))).sorted(), id: \.self) { code in
                    let held = player.activeKeys.contains(code)
                    VStack(spacing: 4) {
                        Text(keyLabel(code)).font(.system(.title3, design: .rounded).weight(.semibold))
                        Text(held ? "HELD" : "UP").font(.caption2.weight(.medium))
                        if held, let confidence = player.heldKeyConfidence[code] {
                            Text(confidenceLabel(confidence)).font(.caption2.monospacedDigit())
                        }
                    }
                    .frame(maxWidth: .infinity, minHeight: 64)
                    .foregroundStyle(held ? Color.white : Color.secondary)
                    .background(held ? Color.teal : Color.secondary.opacity(0.10), in: RoundedRectangle(cornerRadius: 12))
                    .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Color.secondary.opacity(0.18)))
                    .accessibilityLabel(keyLabel(code) + (held ? " held" : " released"))
                }
            }
            HStack {
                ForEach(Array(Set([0, 1, 2] + Array(player.activeButtons))).sorted(), id: \.self) { button in
                    Label("Mouse \(button)", systemImage: "computermouse")
                        .font(.caption.weight(.medium))
                        .padding(8)
                        .background(player.activeButtons.contains(button) ? Color.teal.opacity(0.3) : Color.secondary.opacity(0.10), in: Capsule())
                }
            }
        }
        .padding(16)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 24))
    }

    private func latencyLabel(_ ms: Double) -> String {
        ms > 0 ? String(format: "%.1f ms", ms) : "—"
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.system(.title2, design: .rounded).weight(.semibold)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.6)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 16))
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
            Text("Live diagnostics").font(.headline)
            detail("Game focus", player.focusState)
            detail("Inference", player.inferenceState)
            detail("Stuck detection", player.stuckStatus)
            detail("Recovery movements", String(player.recoveryActions))
            detail("Blocked by focus", String(player.suppressedActions))
            detail("Cancelled actions", String(player.cancelledActions))
            detail("Duplicate actions", String(player.duplicateActions))
            detail("Last action", player.lastExecuted)
            detail("Keys held", player.activeKeys.isEmpty ? "None" : player.activeKeys.map { keyLabel($0) + confidenceLabel(player.heldKeyConfidence[$0]) }.joined(separator: ", "))
            detail("Mouse buttons", player.activeButtons.isEmpty ? "None" : player.activeButtons.map { "Button \($0)" + confidenceLabel(player.heldButtonConfidence[$0]) }.joined(separator: ", "))
            detail("Mouse prediction", player.mousePredictionStatus)
            Spacer(minLength: 0)
            Text("Executed mouse movement · normalized dx/dy").font(.caption)
            Chart {
                RuleMark(y: .value("Zero", 0)).foregroundStyle(.secondary.opacity(0.5))
                ForEach(player.mouseSamples) { sample in
                    LineMark(x: .value("Action", sample.id), y: .value("Delta", sample.dx))
                        .foregroundStyle(by: .value("Axis", "X"))
                    LineMark(x: .value("Action", sample.id), y: .value("Delta", sample.dy))
                        .foregroundStyle(by: .value("Axis", "Y"))
                }
            }
            .chartForegroundStyleScale(["X": Color.blue, "Y": Color.orange])
            .frame(maxHeight: .infinity)
        }
        .padding(14)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
    }

    private var scheduledActions: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Scheduled actions").font(.headline)
                Spacer()
                Text("\(player.plannedActions.count) pending").font(.caption).foregroundStyle(.secondary)
            }
            if player.plannedActions.isEmpty {
                Text("No actions currently scheduled.").foregroundStyle(.secondary)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        ForEach(Array((showAllScheduledActions ? player.plannedActions : Array(player.plannedActions.prefix(12))).enumerated()), id: \.offset) { entry in
                            HStack(spacing: 12) {
                                Text(String(format: "+%.3f s", entry.element.delay)).monospacedDigit()
                                Text(actionLabel(entry.element)).lineLimit(1).minimumScaleFactor(0.7)
                                Spacer(minLength: 0)
                            }.font(.callout)
                        }
                    }
                }
                if player.plannedActions.count > 12 {
                    Button(showAllScheduledActions ? "Show fewer" : "Show all \(player.plannedActions.count) actions") {
                        showAllScheduledActions.toggle()
                    }
                    .buttonStyle(.link)
                }
            }
            Spacer(minLength: 0)
            Text("F12 stops AI control and releases held inputs.").font(.caption).foregroundStyle(.secondary)
        }
        .padding(14)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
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

    private func startControl() async {
        if player.running && player.humanTakeover { player.resumeAfterTakeover(); return }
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
            return
        }
        if modelMode == "mlp" && (player.speedLimiterEnabled || player.recoveryEnabled) && speedSessionPath.isEmpty {
            lastStartRequest = "Select a speedometer session to use driving assistance, or disable both assistance features."
            return
        }
        player.speedSession = speedSessionPath.isEmpty ? nil : URL(fileURLWithPath: speedSessionPath)
        player.python = trainer.python
        if player.checkpoint.isEmpty { chooseCheckpoint("best.pt") }
        player.singleFramePlayback = modelMode == "simple" || modelMode == "mlp"
        player.captureConfiguration = recorder.configuration
        player.selectedTargetID = recorder.selectedTargetID
        await player.start()
    }

    private func projectID(for target: CaptureTarget) -> String {
        "window-app:" + (target.name.components(separatedBy: " — ").first ?? target.name)
    }

    private func refreshProjectWindow() async {
        // Capture source is selected in the shared header.
    }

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
}

private struct DrivingSpeedDial: View {
    let speed: Double?
    let limit: Double?
    var isLimit = false
    private var maximum: Double {
        max(160, ceil(max(speed.flatMap { $0.isFinite ? $0 : nil } ?? 0, limit.flatMap { $0.isFinite ? $0 : nil } ?? 0) / 40) * 40)
    }
    private func angle(_ value: Double) -> Double {
        -135 + 270 * min(1, max(0, value / maximum))
    }
    var body: some View {
        GeometryReader { geo in
            let d = min(geo.size.width, geo.size.height)
            ZStack {
                Circle().fill(.quaternary)
                Circle().trim(from: 0, to: 0.75)
                    .stroke(.secondary.opacity(0.25), style: StrokeStyle(lineWidth: 7, lineCap: .round))
                    .rotationEffect(.degrees(135)).padding(8)
                ForEach(0...40, id: \.self) { i in
                    Capsule().fill(Color.secondary)
                        .frame(width: i % 5 == 0 ? 2 : 1, height: i % 5 == 0 ? 10 : 5)
                        .offset(y: -d * 0.40)
                        .rotationEffect(.degrees(-135 + Double(i) * 6.75))
                }
                ForEach(0...4, id: \.self) { i in
                    let a = angle(maximum * Double(i) / 4) * .pi / 180
                    Text("\(Int(maximum * Double(i) / 4))").font(.caption2.monospacedDigit())
                        .offset(x: sin(a) * d * 0.32, y: -cos(a) * d * 0.32)
                }
                if let limit, limit.isFinite {
                    Capsule().fill(.red).frame(width: 5, height: 16)
                        .offset(y: -d * 0.43).rotationEffect(.degrees(angle(limit)))
                }
                if let speed, speed.isFinite {
                    Capsule().fill(limit.map { speed > $0 } == true ? Color.red : Color.teal)
                        .frame(width: 4, height: d * 0.36)
                        .offset(y: -d * 0.18)
                        .rotationEffect(.degrees(angle(speed)))
                        .animation(.smooth(duration: 0.25), value: speed)
                }
                Circle().fill(Color.secondary).frame(width: 9, height: 9)
                VStack(spacing: 1) {
                    Text(speed.map { String(format: "%.0f", $0) } ?? "—")
                        .font(.system(size: 28, weight: .semibold, design: .rounded)).monospacedDigit()
                        .contentTransition(.numericText())
                    Text(isLimit ? "LIMIT · km/h" : "km/h").font(.caption).foregroundStyle(.secondary)
                }.offset(y: d * 0.27)
            }
            .frame(width: d, height: d)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .accessibilityLabel(isLimit ? "Maximum speed" : "Current speed")
        .accessibilityValue(speed.map { String(format: "%.1f kilometers per hour", $0) } ?? "Unknown")
    }
}
