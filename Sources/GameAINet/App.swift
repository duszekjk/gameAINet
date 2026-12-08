import SwiftUI

@main
struct GameAINetApp: App {
    @StateObject private var recorder = Recorder()
    @StateObject private var trainer = TrainingController()

    var body: some Scene {
        WindowGroup("Game AI Recorder") {
            TabView {
                RecorderView(recorder: recorder)
                    .tabItem { Label("Recording", systemImage: "record.circle") }
                TrainingView(trainer: trainer)
                    .tabItem { Label("Training", systemImage: "chart.xyaxis.line") }
            }
            .frame(minWidth: 700, minHeight: 680)
        }
        .windowResizability(.contentSize)
    }
}
