import AppKit
import Carbon
import Charts
import SwiftUI
import UniformTypeIdentifiers

struct PlayView: View {
    @ObservedObject var player: PlayController
    @ObservedObject var trainer: TrainingController
    @ObservedObject var projects: ProjectStore
    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
    private var projectID: String { projects.selectedProjectID }
    @State private var startHotkey: GlobalHotkey?
    @State private var stopHotkey: GlobalHotkey?
    @State private var hotkeyError: String?
    @State private var showAllScheduledActions = false

    var body: some View {
        Group {
            if player.running { playingDashboard } else { configurationForm }
        }
        .onAppear {
            player.python = trainer.python
            if player.checkpoint.isEmpty || modelMode != "vision" { chooseCheckpoint("best.pt") }
            Task { await refreshProjectWindow() }
            if startHotkey == nil {
                let shortcut = GlobalHotkey(keyCode: UInt32(kVK_F1), modifiers: 0, identifier: 3) {
                    Task { @MainActor in
                        if player.humanTakeover { player.resumeAfterTakeover() }
                        else { await startControl() }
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
        .onChange(of: player.selectedTargetID) { id in
            guard !player.running, !id.isEmpty,
                  let target = player.targets.first(where: { $0.id == id }) else { return }
            let idForWindow = projectID(for: target)
            if projects.project(id: idForWindow) != nil && projectID != idForWindow {
                projects.selectedProjectID = idForWindow
            }
        }
        .onChange(of: projectID) { _ in
            chooseCheckpoint("best.pt")
            Task { await refreshProjectWindow() }
        }
        .onChange(of: modelMode) { _ in
            if !player.running { chooseCheckpoint("best.pt") }
        }
        .onChange(of: trainer.output) { _ in
            chooseCheckpoint("best.pt")
        }
        .task(id: projectID) {
            while !Task.isCancelled {
                if !player.running && !projectID.isEmpty && !player.targets.contains(where: { projectID(for: $0) == projectID }) {
                    await refreshProjectWindow()
                }
                try? await Task.sleep(nanoseconds: 10_000_000_000)
            }
        }
    }

    private var configurationForm: some View {
        Form {
            Section("Project and model") {
                Picker("Training approach", selection: $modelMode) {
                    Text("Vision + controls (advanced)").tag("vision")
                    Text("Vision + controls (simple)").tag("simple")
                    Text("YOLO boxes → MLP").tag("mlp")
                }
                Picker("Project", selection: $projects.selectedProjectID) {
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
            Section("Keyboard prediction") {
                HStack {
                    Text("Minimum event confidence")
                    Slider(value: $player.keyConfidenceThreshold, in: 0.5...0.99, step: 0.01)
                    Text(player.keyConfidenceThreshold.formatted(.percent.precision(.fractionLength(0))))
                        .monospacedDigit().frame(width: 48)
                }
                Text("Multiple confident key transitions can occur in the same prediction tick. Applies on next play session.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Game window") {
                Picker("Window", selection: $player.selectedTargetID) {
                    Text("Choose a window").tag("")
                    ForEach(player.targets) { target in
                        Text(target.name).tag(target.id)
                    }
                }
                Button("Refresh game windows") { Task { await refreshProjectWindow() } }
                if !projectID.isEmpty, let project = projects.project(id: projectID),
                   !player.targets.contains(where: { projectID(for: $0) == projectID }) {
                    Text("Waiting for " + project.name + " window — no other window will be selected.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Text("Only the selected window is captured. Keyboard and mouse events are system-level; keep the game focused.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Live AI diagnostics") {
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
                            .buttonStyle(.borderedProminent)
                            .tint(.red)
                    } else {
                        Button("Start AI control") { Task { await startControl() } }
                            .buttonStyle(.borderedProminent)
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
            VStack(spacing: compact ? 6 : 12) {
                HStack {
                    Label(player.humanTakeover ? "Human correction recording" : "AI playing",
                          systemImage: player.humanTakeover ? "record.circle" : "gamecontroller.fill")
                        .font(.title2.bold())
                    Text(player.status).lineLimit(1).foregroundStyle(.secondary)
                    Spacer()
                    if player.humanTakeover {
                        Button("Resume AI · F1") { player.resumeAfterTakeover() }
                            .buttonStyle(.borderedProminent)
                    }
                    Button("Stop · F12") { Task { await player.stop() } }
                        .buttonStyle(.borderedProminent).tint(.red)
                }
                HStack(spacing: 8) {
                    metric("Frames", String(player.capturedFrames))
                    metric("Predictions", String(player.predictions))
                    metric("Actions sent", String(player.executedActions))
                    metric("Last prediction", player.predictionAge)
                }
                if wide {
                    HStack(alignment: .top, spacing: 12) {
                        diagnostics.frame(maxWidth: .infinity, maxHeight: .infinity)
                        scheduledActions.frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                } else {
                    diagnostics.frame(maxWidth: .infinity, maxHeight: .infinity)
                    scheduledActions.frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .padding(compact ? 7 : 14)
            .frame(width: area.size.width, height: area.size.height)
        }
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.headline).monospacedDigit().lineLimit(1).minimumScaleFactor(0.6)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 10))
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
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))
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
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))
    }

    private func startControl() async {
        if player.humanTakeover { player.resumeAfterTakeover(); return }
        guard !player.running else { return }
        player.correctionDestination = projects.project(id: projectID).map { URL(fileURLWithPath: $0.destinationPath) }
        player.python = trainer.python
        if player.checkpoint.isEmpty { chooseCheckpoint("best.pt") }
        if player.selectedTargetID.isEmpty { await refreshProjectWindow() }
        await player.start()
    }

    private func projectID(for target: CaptureTarget) -> String {
        "window-app:" + (target.name.components(separatedBy: " — ").first ?? target.name)
    }

    private func refreshProjectWindow() async {
        await player.refresh()
        guard !projectID.isEmpty else { return }
        if let match = player.targets.first(where: { projectID(for: $0) == projectID }) {
            player.selectedTargetID = match.id
        } else {
            player.selectedTargetID = ""
        }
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
        let folder: String
        if projectID.isEmpty {
            folder = trainer.output
        } else if let saved = UserDefaults.standard.string(forKey: "GameAINet.projectOutput." + projectID) {
            folder = saved
        } else {
            folder = ""
        }
        guard !folder.isEmpty else {
            player.checkpoint = ""
            return
        }
        let filename = modelMode == "simple" ? "simple/" + name : (modelMode == "mlp" ? "mlp/" + name : name)
        let candidate = URL(fileURLWithPath: folder).appendingPathComponent(filename).path
        player.checkpoint = candidate
    }
}
