import SwiftUI
import Combine
#if os(macOS)
import AppKit
#endif

struct DetectorBenchmarkView: View {
#if os(macOS)
    let dataset: String
    let output: String
    let python: String
    let confidence: Double
    let busy: Bool
    let monitor: TrainingController
    @ObservedObject var controller: DetectorBenchmarkController
#else
    @StateObject private var controller = MobileBenchmarkPresentation()
#endif
    var session: ProjectSessionBindings = .local
    @State private var selected = 0
    @State private var automatic = true
    private var running: Bool { session.bool("benchmark.running", fallback: localRunning) }
    private var fineTuning: Bool { session.bool("benchmark.fineTuning", fallback: controller.fineTuning) }
    private var status: String { session.string("benchmark.status", fallback: controller.status) }
    private var latest: Int { session.integerValue("benchmark.latest", fallback: controller.latest) }
    private var total: Int { session.integerValue("benchmark.total", fallback: controller.total) }
    private var trainingEpoch: Int { session.integerValue("benchmark.trainingEpoch", fallback: controller.trainingEpoch) }
    private var trainingTotal: Int { session.integerValue("benchmark.trainingTotal", fallback: controller.trainingTotal) }
    private var annotationCount: Int { session.integerValue("benchmark.annotationCount", fallback: controller.annotationCount) }
    private var metrics: [String: Double] { session.numbers("benchmark.trainingMetrics", local: controller.trainingMetrics) }
    private var localRunning: Bool {
#if os(macOS)
        controller.process != nil
#else
        false
#endif
    }
    private var blocked: Bool {
        if session.isRemote { return session.bool("host.busy", fallback: true) }
#if os(macOS)
        return busy || dataset.isEmpty || localRunning
#else
        return true
#endif
    }
    private func start(fineTune: Bool = false) {
#if os(macOS)
        controller.start(dataset: dataset, output: output, python: python, confidence: confidence, monitor: monitor, fineTune: fineTune)
#endif
    }
    private func stop() {
#if os(macOS)
        controller.process?.terminate()
#endif
    }
    var body: some View {
        GeometryReader { viewport in
        WorkspaceSurface {
                WorkspaceHeading(title: "Detector benchmark", subtitle: "Compare inference and fine-tune detectors", icon: "speedometer")
        GlassEffectContainer(spacing: 12) {
        WorkspaceMosaic(viewport: viewport.size) {
                        WorkspaceSharedControls()

            WorkspacePanel(title: "Benchmark and fine-tuning", icon: "slider.horizontal.3", compact: true) {
                Button("Benchmark 200 frames", systemImage: "speedometer") { session.action("benchmark.start") { start() } }.buttonStyle(.glassProminent).disabled(blocked)
                Stepper("Fine-tune frames: \(session.integerValue("benchmark.fineTuneCount", fallback: controller.fineTuneCount))", value: session.integer($controller.fineTuneCount, field: "benchmark.fineTuneCount"), in: 500...10_000, step: 500).disabled(running)
                HStack {
                Button("Fine-tune detector") { session.action("benchmark.fineTune") { start(fineTune: true) } }.buttonStyle(.glass).disabled(blocked)
                Button("Stop", systemImage: "stop.fill") { session.action("benchmark.stop") { stop() } }.buttonStyle(.glass).tint(.red).disabled(!running)
                            }
            }.workspaceCell(.small)
            WorkspacePanel(title: "Preview navigation", icon: "photo", compact: true) {
                HStack {
                    Toggle("Follow newest", isOn: $automatic).onChange(of: automatic) { _, value in if value { selected = max(0,latest) } }
                    Spacer()
                    Text("\(latest < 0 ? 0 : selected+1) / \(total)")
                }
                HStack {
                    Button("Previous", systemImage: "chevron.left") { automatic = false; selected -= 1 }.buttonStyle(.glass).disabled(selected <= 0)
                    Button("Next", systemImage: "chevron.right") { automatic = false; selected += 1 }.buttonStyle(.glass).disabled(selected >= latest)
                }
            }.workspaceCell(.small)
            WorkspacePanel(title: "Progress", icon: "clock") {
            Text(status).font(.callout).foregroundStyle(.secondary)
            if fineTuning {
                ProgressView(value: Double(trainingTotal > 0 ? trainingEpoch : annotationCount), total: Double(max(1,trainingTotal > 0 ? trainingTotal : session.integerValue("benchmark.fineTuneCount", fallback: controller.fineTuneCount))))
            } else {
                ProgressView(value: Double(max(0,latest+1)), total: Double(max(1,total)))
            }
            }.workspaceCell(.wide)
            if fineTuning && trainingTotal > 0 {
                WorkspacePanel(title: "Fine-tuning results", icon: "slider.horizontal.3") {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Epoch \(trainingEpoch) / \(trainingTotal)").font(.title2.bold())
                        Text(String(format: "Elapsed %.1f min · ETA %.1f min", session.doubleValue("benchmark.trainingElapsed", fallback: controller.trainingElapsed) / 60, session.doubleValue("benchmark.trainingETA", fallback: controller.trainingETA) / 60))
                        ForEach(metrics.keys.sorted(), id: \.self) { key in
                            HStack {
                                Text(key)
                                Spacer()
                                Text(String(format: "%.5f", metrics[key] ?? 0)).monospacedDigit()
                            }
                        }
#if os(macOS)
                        if !session.isRemote, let image = NSImage(contentsOfFile: controller.trainingPlot) {
                            Image(nsImage: image).resizable().scaledToFit()
                        }
#endif
#if os(macOS)
                        if !session.isRemote, let image = NSImage(contentsOfFile: controller.trainingPreview) {
                            Text("Validation predictions").font(.headline)
                            Image(nsImage: image).resizable().scaledToFit()
                        }
#endif
                        DisclosureGroup("Training log") {
                            Text(session.string("benchmark.consoleLog", fallback: controller.consoleLog)).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                        }
                    }
                }.workspaceCell(.large)
            } else if fineTuning {
                WorkspacePanel(title: "Teacher annotations", icon: "slider.horizontal.3") {
                Text(session.string("benchmark.teacherStatus", fallback: controller.teacherStatus)).font(.headline)
                HStack(alignment: .top) {
                    ForEach(["original","mapillary"], id: \.self) { name in
                        VStack {
                            Text(name == "mapillary" ? "Mapillary · 512 × 512" : "Original").font(.caption.bold())
#if os(macOS)
                            if !session.isRemote && !controller.teacherFolder.isEmpty, let image = NSImage(contentsOfFile: URL(fileURLWithPath: controller.teacherFolder).appendingPathComponent(name + ".png").path) {
                                Image(nsImage: image).resizable().interpolation(.none).scaledToFit()
                            } else { Text("Waiting for preview").font(.caption) }
#else
Text("Preview transfer deferred").font(.caption)
#endif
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
        }.onAppear { if automatic { selected = max(0, latest) } }
        .onChange(of: latest) { _, value in if automatic { selected = max(0, value) } }
    }
    private func displayedStats(_ name: String) -> [String: Double]? {
        if session.isRemote { return session.numbers("benchmark.stats." + name) }
        return controller.stats[name]
    }
    private func displayedError(_ name: String) -> String? {
        if session.isRemote { let value = session.string("benchmark.errors." + name, fallback: ""); return value.isEmpty ? nil : value }
        return controller.errors[name]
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
            if let stat = displayedStats(name), let ms = stat["mean_ms"], let fps = stat["fps"], let p95 = stat["p95_ms"] {
                HStack {
                    VStack(alignment: .leading) { Text("Latency").font(.caption); Text(String(format: "%.1f ms", ms)).font(.title2.monospacedDigit()) }
                    Spacer()
                    VStack(alignment: .trailing) { Text("Throughput").font(.caption); Text(String(format: "%.1f FPS", fps)).font(.title2.monospacedDigit()) }
                }
                    .help(String(format: "Mean %.1f ms · p95 %.1f ms · %.1f FPS", ms, p95, fps))
            }
            if let error = displayedError(name) {
                Text(error).font(.caption).foregroundStyle(.red)
            }
            #if os(macOS)
            if !session.isRemote, latest >= 0, let image = NSImage(contentsOfFile: URL(fileURLWithPath: controller.folder).appendingPathComponent(String(format: "%04d", selected)).appendingPathComponent(name + ".jpg").path) {
                Image(nsImage: image).resizable().scaledToFit()
            } else {
                Text(session.isRemote ? "Preview transfer deferred" : "No result").frame(maxWidth: .infinity, minHeight: 100)
            }
#else
            Text("Preview transfer deferred").frame(maxWidth: .infinity, minHeight: 100)
#endif
        }.frame(width: width, alignment: .leading).padding(8)
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
    }

}

#if os(macOS)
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

#else
private final class MobileBenchmarkPresentation: ObservableObject {
    @Published var fineTuneCount = 1000
    let fineTuning = false
    let status = "", consoleLog = "", teacherStatus = ""
    let latest = -1, total = 200, trainingEpoch = 0, trainingTotal = 0, annotationCount = 0
    let trainingElapsed = 0.0, trainingETA = 0.0
    let trainingMetrics: [String: Double] = [:]
    let stats: [String: [String: Double]] = [:]
    let errors: [String: String] = [:]
}
#endif
