import SwiftUI
import AppKit

@main
struct GameAINetApp: App {
    @StateObject private var recorder = Recorder()
    @StateObject private var trainer = TrainingController()
    @StateObject private var player = PlayController()
    @StateObject private var projects = ProjectStore()

    init() {
        // A SwiftPM executable launched from Terminal may otherwise remain non-activating.
        NSApplication.shared.setActivationPolicy(.regular)
    }

    var body: some Scene {
        WindowGroup("Game AI Recorder") {
            TabView {
                RecorderView(recorder: recorder, projects: projects)
                    .tabItem { Label("Recording", systemImage: "record.circle") }
                TrainingView(trainer: trainer, projects: projects)
                    .tabItem { Label("Training", systemImage: "chart.xyaxis.line") }
                PlayView(player: player, trainer: trainer, projects: projects)
                    .tabItem { Label("Play", systemImage: "gamecontroller") }
                ArchitectureComparisonView()
                    .tabItem { Label("Architecture", systemImage: "point.3.connected.trianglepath.dotted") }
            }
            .frame(minWidth: 700, minHeight: 680)
            .onAppear {
                NSApplication.shared.setActivationPolicy(.regular)
                NSApplication.shared.activate(ignoringOtherApps: true)
            }
            .background(WindowCloseObserver {
                trainer.stopForWindowClose()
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
