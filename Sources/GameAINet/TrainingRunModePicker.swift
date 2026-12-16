import SwiftUI
import Foundation

struct TrainingRunModePicker: View {
    @Binding var resume: Bool
    let output: String
    let folder: String

    private var checkpointExists: Bool {
        !output.isEmpty && FileManager.default.fileExists(atPath: URL(fileURLWithPath: output).appendingPathComponent(folder).appendingPathComponent("latest.pt").path)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Picker("Training mode", selection: $resume) {
                Text("Start new training").tag(false)
                Text("Resume previous training").tag(true)
            }.pickerStyle(.segmented)
            Label(checkpointExists ? "Saved checkpoint available" : "No saved checkpoint (latest.pt)", systemImage: checkpointExists ? "checkmark.circle" : "info.circle")
                .font(.caption).foregroundStyle(.secondary)
            if resume && !checkpointExists {
                Text("Resume is unavailable. Select Start new training.").foregroundStyle(.orange)
            }
        }
        .onAppear { if !checkpointExists { resume = false } }
        .onChange(of: output) { if !checkpointExists { resume = false } }
        .onChange(of: folder) { if !checkpointExists { resume = false } }
    }
}
