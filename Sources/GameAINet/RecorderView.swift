import AppKit
import SwiftUI

struct RecorderView: View {
    @ObservedObject var recorder: Recorder
    @State private var destination: URL = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("GameAINet", isDirectory: true)

    @State private var customWidthText = "960"
    @State private var customHeightText = "540"

    var body: some View {
        Form {
            Section("Capture source") {
                Picker("Area", selection: $recorder.configuration.area) {
                    ForEach(CaptureArea.allCases) { Text($0.rawValue).tag($0) }
                }
                Picker("Source", selection: $recorder.selectedTargetID) {
                    ForEach(recorder.availableTargets) { Text($0.name).tag($0.id) }
                }
                HStack {
                    Button("Refresh sources") { Task { await recorder.refreshTargets() } }
                    Spacer()
                    Text("Choose the game window or display before recording.")
                        .foregroundStyle(.secondary)
                }
                if recorder.configuration.area == .center {
                    HStack {
                        Text("Center width/height")
                        Slider(value: $recorder.configuration.centerFraction, in: 0.1...1, step: 0.05)
                        Text("\(Int(recorder.configuration.centerFraction * 100))%")
                            .monospacedDigit()
                    }
                }
            }

            Section("Screenshots") {
                Picker("Resolution", selection: $recorder.configuration.outputSize) {
                    ForEach(OutputSize.allCases) { Text($0.rawValue).tag($0) }
                }
                if recorder.configuration.outputSize == .custom {
                    HStack(spacing: 10) {
                        Text("Width")
                        TextField("", text: $customWidthText)
                            .textFieldStyle(.roundedBorder)
                            .labelsHidden()
                            .frame(width: 100)
                            .onChange(of: customWidthText) { newValue in
                                if let value = Int(newValue), value > 0 {
                                    recorder.configuration.customWidth = value
                                }
                            }
                        Text("×")
                        Text("Height")
                        TextField("", text: $customHeightText)
                            .textFieldStyle(.roundedBorder)
                            .labelsHidden()
                            .frame(width: 100)
                            .onChange(of: customHeightText) { newValue in
                                if let value = Int(newValue), value > 0 {
                                    recorder.configuration.customHeight = value
                                }
                            }
                        Spacer()
                    }
                }
                Picker("Frames per second", selection: $recorder.configuration.framesPerSecond) {
                    ForEach(RecorderConfiguration.frameRateOptions, id: \.self) { rate in
                        Text(rate.formatted(.number.precision(.fractionLength(0...1))) + " FPS").tag(rate)
                    }
                }
                Picker("Image format", selection: $recorder.configuration.imageEncoding) {
                    ForEach(ImageEncoding.allCases) { Text($0.rawValue).tag($0) }
                }
                if recorder.configuration.imageEncoding == .jpeg {
                    HStack {
                        Text("JPEG quality")
                        Slider(value: $recorder.configuration.jpegQuality, in: 0.3...1)
                        Text("\(Int(recorder.configuration.jpegQuality * 100))%")
                    }
                }
            }

            Section("Timestamped events") {
                Toggle("Keyboard key down/up", isOn: $recorder.configuration.captureKeyboard)
                Toggle("Mouse button down/up and dragging", isOn: $recorder.configuration.captureMouseButtons)
                Toggle("Mouse movement", isOn: $recorder.configuration.captureMouseMovement)
                Toggle("Scrolling", isOn: $recorder.configuration.captureScroll)
                Text("Events are recorded independently of screenshot frequency. Physical keycodes are stored, not typed characters.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Section("Recording location") {
                HStack {
                    Text(destination.path).lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Button("Choose…") { chooseDestination() }
                }
            }

            Section {
                HStack {
                    if recorder.isRecording {
                        Button("Stop recording") { Task { await recorder.stop() } }
                            .keyboardShortcut(".", modifiers: [.command])
                    } else {
                        Button("Start recording") {
                            Task { await recorder.start(destination: destination) }
                        }
                        .keyboardShortcut("r", modifiers: [.command])
                        .disabled(recorder.availableTargets.isEmpty)
                    }
                    Spacer()
                    Text(recorder.status)
                        .foregroundStyle(recorder.isRecording ? .red : .secondary)
                }
                if let path = recorder.lastSessionURL {
                    HStack {
                        Text("Last session: \(path.lastPathComponent)").lineLimit(1)
                        Spacer()
                        Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([path]) }
                    }
                }
                if let error = recorder.errorText {
                    Text(error).foregroundStyle(.red).textSelection(.enabled)
                }
            }
        }
        .formStyle(.grouped)
        .padding(12)
        .disabled(recorder.isRecording && recorder.status == "Stopping…")
        .task { await recorder.refreshTargets() }
        .onChange(of: recorder.configuration.area) { _ in
            Task { await recorder.refreshTargets() }
        }
    }

    private func chooseDestination() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url {
            destination = url
        }
    }
}
