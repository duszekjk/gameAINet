import SwiftUI

@main
struct GameAINetApp: App {
    @StateObject private var recorder = Recorder()

    var body: some Scene {
        WindowGroup("Game AI Recorder") {
            RecorderView(recorder: recorder)
                .frame(minWidth: 620, minHeight: 640)
        }
        .windowResizability(.contentSize)
    }
}
