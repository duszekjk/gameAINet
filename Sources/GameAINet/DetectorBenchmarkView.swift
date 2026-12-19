import SwiftUI
import Combine
import AppKit

struct DetectorBenchmarkView: View {
    let dataset: String
    let output: String
    let python: String
    let confidence: Double
    let busy: Bool
    let monitor: TrainingController
    @ObservedObject var controller: DetectorBenchmarkController
    var session: ProjectSessionBindings = .local
    @State private var selected = 0
    @State private var automatic = true
    var body: some View {
        GeometryReader { viewport in
        WorkspaceSurface {
                WorkspaceHeading(title: "Detector benchmark", subtitle: "Compare inference and fine-tune detectors", icon: "speedometer")
        GlassEffectContainer(spacing: 12) {
        WorkspaceMosaic(viewport: viewport.size) {
                        WorkspaceSharedControls()

            WorkspacePanel(title: "Benchmark and fine-tuning", icon: "slider.horizontal.3", compact: true) {
                Button("Benchmark 200 frames", systemImage: "speedometer") { session.action("benchmark.start") { controller.start(dataset: dataset, output: output, python: python, confidence: confidence, monitor: monitor) } }.buttonStyle(.glassProminent).disabled(controller.process != nil || (session.isRemote ? session.bool("host.busy", fallback: false) : busy || dataset.isEmpty))
                Stepper("Fine-tune frames: \(controller.fineTuneCount)", value: session.integer($controller.fineTuneCount, field: "benchmark.fineTuneCount"), in: 500...10_000, step: 500).disabled(controller.process != nil)
                HStack {
                Button("Fine-tune detector") { session.action("benchmark.fineTune") { controller.start(dataset: dataset, output: output, python: python, confidence: confidence, monitor: monitor, fineTune: true) } }.buttonStyle(.glass).disabled(controller.process != nil || busy || dataset.isEmpty)
                Button("Stop", systemImage: "stop.fill") { session.action("benchmark.stop") { controller.process?.terminate() } }.buttonStyle(.glass).tint(.red).disabled(controller.process == nil)
                            }
            }.workspaceCell(.small)
            WorkspacePanel(title: "Preview navigation", icon: "photo", compact: true) {
                HStack {
                    Toggle("Follow newest", isOn: $automatic).onChange(of: automatic) { _, value in if value { selected = max(0,controller.latest) } }
                    Spacer()
                    Text("\(controller.latest < 0 ? 0 : selected+1) / \(controller.total)")
                }
                HStack {
                    Button("Previous", systemImage: "chevron.left") { automatic = false; selected -= 1 }.buttonStyle(.glass).disabled(selected <= 0)
                    Button("Next", systemImage: "chevron.right") { automatic = false; selected += 1 }.buttonStyle(.glass).disabled(selected >= controller.latest)
                }
            }.workspaceCell(.small)
            WorkspacePanel(title: "Progress", icon: "clock") {
            Text(controller.status).font(.callout).foregroundStyle(.secondary)
            if controller.fineTuning {
                ProgressView(value: Double(controller.trainingTotal > 0 ? controller.trainingEpoch : controller.annotationCount), total: Double(max(1,controller.trainingTotal > 0 ? controller.trainingTotal : controller.fineTuneCount)))
            } else {
                ProgressView(value: Double(max(0,controller.latest+1)), total: Double(max(1,controller.total)))
            }
            }.workspaceCell(.wide)
            if controller.fineTuning && controller.trainingTotal > 0 {
                WorkspacePanel(title: "Fine-tuning results", icon: "slider.horizontal.3") {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Epoch \(controller.trainingEpoch) / \(controller.trainingTotal)").font(.title2.bold())
                        Text(String(format: "Elapsed %.1f min · ETA %.1f min", controller.trainingElapsed / 60, controller.trainingETA / 60))
                        ForEach(controller.trainingMetrics.keys.sorted(), id: \.self) { key in
                            HStack {
                                Text(key)
                                Spacer()
                                Text(String(format: "%.5f", controller.trainingMetrics[key] ?? 0)).monospacedDigit()
                            }
                        }
                        if let image = NSImage(contentsOfFile: controller.trainingPlot) {
                            Image(nsImage: image).resizable().scaledToFit()
                        }
                        if let image = NSImage(contentsOfFile: controller.trainingPreview) {
                            Text("Validation predictions").font(.headline)
                            Image(nsImage: image).resizable().scaledToFit()
                        }
                        DisclosureGroup("Training log") {
                            Text(controller.consoleLog).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                        }
                    }
                }.workspaceCell(.large)
            } else if controller.fineTuning {
                WorkspacePanel(title: "Teacher annotations", icon: "slider.horizontal.3") {
                Text(controller.teacherStatus).font(.headline)
                HStack(alignment: .top) {
                    ForEach(["original","mapillary"], id: \.self) { name in
                        VStack {
                            Text(name == "mapillary" ? "Mapillary · 512 × 512" : "Original").font(.caption.bold())
                            if !controller.teacherFolder.isEmpty, let image = NSImage(contentsOfFile: URL(fileURLWithPath: controller.teacherFolder).appendingPathComponent(name + ".png").path) {
                                Image(nsImage: image).resizable().interpolation(.none).scaledToFit()
                            } else { Text("Waiting for preview").font(.caption) }
                        }.frame(maxWidth: .infinity)
                    }
                }
                Text("Mapillary overlay: 50% opacity · unmapped classes ignored in training").font(.caption)
                }.workspaceCell(.large)
            } else {
                GeometryReader { geometry in
                    let cellWidth = max(80, (geometry.size.width - 44) / 2)
                    ScrollView(.vertical) {
                        HStack(alignment: .top, spacing: 12) {
                            preview("sems256", title: "YOLO26s-sem · Original · 256 × 256", width: cellWidth)
                            preview("semft256", title: "YOLO26s-sem · Fine-tuned · 256 × 256", width: cellWidth)
                        }
                    }
                }.workspaceCell(.large)
            }
        }
        }
        }
        }.onAppear { if automatic { selected = max(0, controller.latest) } }
        .onChange(of: controller.latest) { _, value in if automatic { selected = max(0, value) } }
    }
    private func columnTitle(_ name: String) -> String {
        switch name {
        case "crop256": return "256 × 256 · stretched"
        case "crop192": return "256 × 192"
        case "crop320": return "320 × 224"
        default:
            let size = String(name.suffix(3))
            return "\(size) × \(size)"
        }
    }

    private func preview(_ name: String, title: String, width: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.headline)
            if let stat = controller.stats[name], let ms = stat["mean_ms"], let fps = stat["fps"], let p95 = stat["p95_ms"] {
                HStack {
                    VStack(alignment: .leading) { Text("Latency").font(.caption); Text(String(format: "%.1f ms", ms)).font(.title2.monospacedDigit()) }
                    Spacer()
                    VStack(alignment: .trailing) { Text("Throughput").font(.caption); Text(String(format: "%.1f FPS", fps)).font(.title2.monospacedDigit()) }
                }
                    .help(String(format: "Mean %.1f ms · p95 %.1f ms · %.1f FPS", ms, p95, fps))
            }
            if let error = controller.errors[name] {
                Text(error).font(.caption).foregroundStyle(.red)
            }
            if controller.latest >= 0, let image = NSImage(contentsOfFile: URL(fileURLWithPath: controller.folder).appendingPathComponent(String(format: "%04d", selected)).appendingPathComponent(name + ".jpg").path) {
                Image(nsImage: image).resizable().scaledToFit()
            } else {
                Text("No result").frame(maxWidth: .infinity, minHeight: 100)
            }
        }.frame(width: width, alignment: .leading).padding(8)
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
    }

}

@MainActor
final class DetectorBenchmarkController: ObservableObject {
    @Published var trainingEpoch = 0
    @Published var trainingTotal = 0
    @Published var trainingMetrics: [String: Double] = [:]
    @Published var trainingPlot = ""
    @Published var trainingPreview = ""
    @Published var trainingElapsed = 0.0
    @Published var trainingETA = 0.0
    @Published var consoleLog = ""
    @Published var annotationCount = 0
    @Published var fineTuneCount = 1000
    @Published var fineTuning = false
    @Published var teacherFolder = ""
    @Published var teacherStatus = ""
    @Published var process: Process?
    @Published var folder = ""
    @Published var latest = -1
    @Published var total = 200
    @Published var status = "Ready"
    @Published var stats: [String: [String: Double]] = [:]
    @Published var resolutions: [String: String] = [:]
    @Published var errors: [String: String] = [:]

    func resetResults() {
        guard process == nil else { return }
        trainingEpoch = 0; trainingTotal = 0; trainingMetrics = [:]; trainingPlot = ""; trainingPreview = ""
        trainingElapsed = 0; trainingETA = 0; consoleLog = ""; annotationCount = 0
        fineTuning = false; teacherFolder = ""; teacherStatus = ""; folder = ""; latest = -1
        total = 200; status = "Ready"; stats = [:]; resolutions = [:]; errors = [:]
    }
    func start(dataset: String, output: String, python: String, confidence: Double, monitor: TrainingController, fineTune: Bool = false) {
        guard process == nil, !dataset.isEmpty else { return }
        fineTuning = fineTune
        teacherFolder = ""; teacherStatus = ""
        trainingEpoch = 0; trainingTotal = 0; trainingMetrics = [:]; trainingPlot = ""; trainingPreview = ""; trainingElapsed = 0; trainingETA = 0; consoleLog = ""; annotationCount = 0
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let dir = URL(fileURLWithPath: output).appendingPathComponent("detector-benchmarks").appendingPathComponent(UUID().uuidString)
        folder = dir.path; latest = -1; stats = [:]; errors = [:]; resolutions = [:]
        let p = Process()
        p.executableURL = URL(fileURLWithPath: python == ".venv/bin/python" ? root.appendingPathComponent(python).path : python)
        p.currentDirectoryURL = root
        p.arguments = ["-u",root.appendingPathComponent("training/detector_benchmark.py").path,"--dataset",dataset,"--output",folder,"--confidence",String(confidence),"--fine-tuned-root",URL(fileURLWithPath: output).deletingLastPathComponent().appendingPathComponent("detector-fine-tuning").path]
        if fineTune {
            p.arguments = ["-u", root.appendingPathComponent("training/fine_tune_detector.py").path, "--dataset", dataset, "--output", URL(fileURLWithPath: output).deletingLastPathComponent().appendingPathComponent("detector-fine-tuning").path, "--count", String(fineTuneCount)]
        }
        if fineTune, !monitor.epochSignalURL.isEmpty {
            p.arguments?.append(contentsOf: ["--epochsignal-url", monitor.epochSignalURL, "--epochsignal-project", monitor.epochSignalProject, "--epochsignal-version", monitor.epochSignalVersion])
            var environment = ProcessInfo.processInfo.environment
            environment["EPOCHSIGNAL_TOKEN"] = monitor.epochSignalToken
            p.environment = environment
        }
        let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
        process = p; status = "Loading models…"
        p.terminationHandler = { finished in DispatchQueue.main.async { [self] in process = nil; status = "Finished (exit \(finished.terminationStatus))" } }
        DispatchQueue.global(qos: .userInitiated).async {
            var pending = Data()
            while true {
                let data = pipe.fileHandleForReading.availableData
                if data.isEmpty { break }
                pending.append(data)
                while let end = pending.firstIndex(of: 10) {
                    let line = Data(pending[..<end]); pending.removeSubrange(...end)
                    if let event = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                        DispatchQueue.main.async { [self] in
                            if event["kind"] as? String == "fine_start" {
                                trainingTotal = event["total"] as? Int ?? 50
                                status = "Fine-tuning detector"
                            } else if event["kind"] as? String == "fine_epoch" {
                                trainingEpoch = event["epoch"] as? Int ?? 0
                                trainingTotal = event["total"] as? Int ?? 50
                                trainingMetrics = event["metrics"] as? [String: Double] ?? [:]
                                trainingElapsed = event["elapsed"] as? Double ?? 0
                                trainingETA = event["eta"] as? Double ?? 0
                                trainingPlot = event["plots"] as? String ?? ""
                                trainingPreview = event["preview"] as? String ?? ""
                                status = "Fine-tuning detector"
                            } else if let path = event["teacher_preview"] as? String {
                                if event["accepted"] as? Bool == true { annotationCount = min(fineTuneCount, annotationCount + 1) }
                                teacherFolder = path
                                let unmapped = event["unmapped_fraction"] as? Double ?? 0
                                teacherStatus = ((event["accepted"] as? Bool ?? false) ? "Accepted" : "Rejected") + String(format: " · Unmapped pixels: %.1f%%", unmapped * 100)
                            } else if let i = event["index"] as? Int {
                                latest = i; total = event["total"] as? Int ?? 200
                                resolutions = event["resolutions"] as? [String:String] ?? [:]
                                stats = event["stats"] as? [String:[String:Double]] ?? [:]
                                errors = event["errors"] as? [String:String] ?? [:]
                                status = "Compared \(i+1) / \(total)"
                            } else if let message = event["message"] as? String { status = message }
                        }
                    } else if fineTune, let message = String(data: line, encoding: .utf8), !message.isEmpty {
                        DispatchQueue.main.async { [self] in consoleLog = String((consoleLog + "\n" + message).suffix(16000)) }
                    }
                }
            }
        }
        do { try p.run() } catch { process = nil; status = error.localizedDescription; try? pipe.fileHandleForWriting.close() }
    }
}
