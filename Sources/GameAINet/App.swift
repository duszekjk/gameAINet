import SwiftUI
import AppKit

@main
struct GameAINetApp: App {
    @StateObject private var recorder = Recorder()
    @StateObject private var trainer = TrainingController()
    @StateObject private var mlp = MLPTrainingController()
    @StateObject private var player = PlayController()
    @StateObject private var projects = ProjectStore()
    @State private var selectedTab = 0
    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
    @AppStorage("GameAINet.simple.simultaneous") private var simultaneous = true
    @AppStorage("GameAINet.simple.includeNone") private var includeNone = true

    init() {
        // A SwiftPM executable launched from Terminal may otherwise remain non-activating.
        NSApplication.shared.setActivationPolicy(.regular)
    }

    var body: some Scene {
        WindowGroup("Game AI Recorder — " + (projects.project(id: projects.selectedProjectID)?.name ?? "No project")) {
            NavigationSplitView {
                List(selection: $selectedTab) {
                    Section("Workspace") {
                        Label("Recording", systemImage: "record.circle").tag(0)
                        Label("Training", systemImage: "chart.xyaxis.line").tag(1)
                        Label("Play", systemImage: "gamecontroller").tag(2)
                    }
                    Section("Analysis") {
                        Label("Benchmark", systemImage: "speedometer").tag(4)
                        Label("Architecture", systemImage: "point.3.connected.trianglepath.dotted").tag(3)
                    }
                }
                .listStyle(.sidebar)
                .navigationSplitViewColumnWidth(min: 170, ideal: 205, max: 260)
            } detail: {
            VStack(spacing: 12) {
                if selectedTab != 3 {
                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            Picker("Area", selection: $recorder.configuration.area) {
                                ForEach(CaptureArea.allCases) { Text($0.rawValue).tag($0) }
                            }
                            Picker("Source", selection: $recorder.selectedTargetID) {
                                Text("Choose a source").tag("")
                                ForEach(recorder.availableTargets) { Text($0.name).tag($0.id) }
                            }
                            Button("Refresh sources", systemImage: "arrow.clockwise") { Task { await recorder.refreshTargets() } }.buttonStyle(.glass)
                        }
                        Picker("Training approach", selection: $modelMode) {
                            Text("Vision + controls (advanced)").tag("vision")
                            Text("Vision + controls (simple)").tag("simple")
                            Text("YOLO boxes → MLP").tag("mlp")
                        }.pickerStyle(.segmented)
                        HStack {
                            Text("Keyboard settings").font(.headline)
                            Toggle("Allow simultaneous keys", isOn: $simultaneous)
                            Toggle("Include no-key class", isOn: $includeNone).disabled(simultaneous)
                            Spacer()
                        }
                        Text("Use the same keyboard settings as the trained checkpoint during playback.").font(.caption).foregroundStyle(.secondary)
                    }
                    .padding(14)
                    .glassEffect(.regular, in: .rect(cornerRadius: 22))
                    .disabled(recorder.isRecording || recorder.isWaiting || trainer.running || mlp.running || player.running)
                }
            if projects.selectedProjectID.isEmpty {
                VStack { Text("Create or open a project to begin."); Button("New Project…") { projects.promptNew() }; Button("Open Project…") { projects.openPanel() } }.frame(maxHeight: .infinity)
            } else {
            Group {
                switch selectedTab {
                case 1: TrainingView(trainer: trainer, projects: projects, mlp: mlp, selectedTab: $selectedTab)
                case 2: PlayView(player: player, trainer: trainer, projects: projects, recorder: recorder)
                case 4: DetectorBenchmarkView(dataset: trainer.dataset, output: trainer.output, python: trainer.python, confidence: mlp.confidence, busy: busy, monitor: trainer)
                case 3: ArchitectureComparisonView()
                default: RecorderView(recorder: recorder, projects: projects)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            }
            .padding(12)
            .tint(selectedTab == 0 ? .red : selectedTab == 2 ? .teal : selectedTab == 4 ? .purple : .blue)
            }
            .frame(minWidth: 950, minHeight: 680)
            .task { await recorder.refreshTargets() }
            .onChange(of: recorder.configuration.area) { _ in Task { await recorder.refreshTargets() } }
            .onChange(of: recorder.selectedTargetID) { id in player.selectedTargetID = id }
            .onChange(of: recorder.configuration) { config in
                if let p = projects.project(id: projects.selectedProjectID) { projects.save(id: p.id, name: p.name, configuration: config, destination: URL(fileURLWithPath: p.destinationPath)) }
            }
            .onChange(of: projects.selectedProjectID) { _ in applyProject() }
            .onAppear { applyProject() }
            .onAppear {
                NSApplication.shared.setActivationPolicy(.regular)
                NSApplication.shared.activate(ignoringOtherApps: true)
            }
            .background(WindowCloseObserver {
                trainer.stopForWindowClose()
                mlp.stopForWindowClose()
                Task { await player.stop() }
            })
        }
        .windowResizability(.contentSize)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Project…") { projects.promptNew() }.keyboardShortcut("n").disabled(busy)
                Button("Open Project…") { projects.openPanel() }.keyboardShortcut("o").disabled(busy)
                Menu("Open Recent") {
                    ForEach(projects.projects) { p in Button(p.name) { projects.open(p.root) } }
                }.disabled(busy)
                Button("Close Project") { projects.selectedProjectID = "" }.disabled(busy)
                Divider()
                Button("Project Management…") { openManagement() }.disabled(busy)
            }
        }
    }

    private var busy: Bool { recorder.isRecording || recorder.isWaiting || trainer.running || mlp.running || player.running || player.starting || player.stopping }
    private func applyProject() {
        guard let p = projects.project(id: projects.selectedProjectID) else { trainer.dataset = ""; trainer.output = ""; return }
        recorder.configuration = p.configuration
        trainer.dataset = p.destinationPath
        trainer.output = p.checkpointPath
        Task { await recorder.refreshTargets() }
    }

    private func openManagement() {
        let window = NSWindow(contentViewController: NSHostingController(rootView: ProjectManagementView(store: projects)))
        window.title = "Project Management"
        window.isReleasedWhenClosed = false
        window.makeKeyAndOrderFront(nil)
    }
}

private struct WindowCloseObserver: NSViewRepresentable {
    let onClose: () -> Void
    func makeNSView(context: Context) -> NSView {
        let view = WindowObserverView()
        view.onClose = onClose
        return view
    }
    func updateNSView(_ nsView: NSView, context: Context) {
        (nsView as? WindowObserverView)?.onClose = onClose
    }
}

private final class WindowObserverView: NSView {
    var onClose: (() -> Void)?
    private weak var observedWindow: NSWindow?
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if let observedWindow {
            NotificationCenter.default.removeObserver(self, name: NSWindow.willCloseNotification, object: observedWindow)
        }
        observedWindow = window
        if let window {
            NotificationCenter.default.addObserver(self, selector: #selector(windowWillClose(_:)), name: NSWindow.willCloseNotification, object: window)
        }
    }
    @objc private func windowWillClose(_ notification: Notification) {
        onClose?()
    }
    deinit {
        NotificationCenter.default.removeObserver(self)
    }
}
