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
    @AppStorage("GameAINet.simple.simultaneous") private var simultaneous = true
    @AppStorage("GameAINet.simple.includeNone") private var includeNone = true

    init() {
        // A SwiftPM executable launched from Terminal may otherwise remain non-activating.
        NSApplication.shared.setActivationPolicy(.regular)
    }

    var body: some Scene {
        WindowGroup("Game AI Recorder") {
            VStack(spacing: 8) {
                if selectedTab != 3 {
                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            Text("Keyboard settings").font(.headline)
                            Toggle("Allow simultaneous keys", isOn: $simultaneous)
                            Toggle("Include no-key class", isOn: $includeNone).disabled(simultaneous)
                            Spacer()
                        }
                        Text("Use the same keyboard settings as the trained checkpoint during playback.").font(.caption).foregroundStyle(.secondary)
                    }
                    .padding(.horizontal)
                    .padding(.top, 8)
                    .disabled(trainer.running || mlp.running || player.running)
                }
            TabView(selection: $selectedTab) {
                RecorderView(recorder: recorder, projects: projects)
                    .tabItem { Label("Recording", systemImage: "record.circle") }
                    .tag(0)
                TrainingView(trainer: trainer, projects: projects, mlp: mlp)
                    .tabItem { Label("Training", systemImage: "chart.xyaxis.line") }
                    .tag(1)
                PlayView(player: player, trainer: trainer, projects: projects)
                    .tabItem { Label("Play", systemImage: "gamecontroller") }
                    .tag(2)
                ArchitectureComparisonView()
                    .tabItem { Label("Architecture", systemImage: "point.3.connected.trianglepath.dotted") }
                    .tag(3)
            }
            }
            .frame(minWidth: 700, minHeight: 680)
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
