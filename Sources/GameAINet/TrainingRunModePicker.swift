import SwiftUI
import Foundation

struct TrainingRunModePicker: View {
    @Binding var resume: Bool
    let output: String
    let folder: String
    var remoteCheckpointExists: Bool? = nil

    private var checkpointExists: Bool {
        if let remoteCheckpointExists { return remoteCheckpointExists }
        return !output.isEmpty && FileManager.default.fileExists(atPath: URL(fileURLWithPath: output).appendingPathComponent(folder).appendingPathComponent("latest.pt").path)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Picker("Training mode", selection: $resume) {
                Text("New training").tag(false)
                Text("Resume").tag(true)
            }.pickerStyle(.segmented).labelsHidden().controlSize(.small).fixedSize(horizontal: false, vertical: true)
            Label(checkpointExists ? "Saved checkpoint available" : "No saved checkpoint (latest.pt)", systemImage: checkpointExists ? "checkmark.circle" : "info.circle")
                .font(.caption2).foregroundStyle(.secondary)
            if resume && !checkpointExists {
                Text("Resume unavailable.").font(.caption2).foregroundStyle(.orange)
            }
        }
        .onAppear { if remoteCheckpointExists == nil && !checkpointExists { resume = false } }
        .onChange(of: output) { if !checkpointExists { resume = false } }
        .onChange(of: folder) { if !checkpointExists { resume = false } }
    }
}
