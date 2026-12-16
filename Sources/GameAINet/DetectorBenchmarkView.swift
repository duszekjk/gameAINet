import SwiftUI
import AppKit

struct DetectorBenchmarkView: View {
    let dataset: String
    let output: String
    let python: String
    let confidence: Double
    let busy: Bool
    @State private var fineTuneCount = 1000
    @State private var fineTuning = false
    @State private var teacherFolder = ""
    @State private var teacherStatus = ""
    @State private var process: Process?
    @State private var folder = ""
    @State private var latest = -1
    @State private var selected = 0
    @State private var total = 200
    @State private var automatic = true
    @State private var status = "Ready"
    @State private var stats: [String: [String: Double]] = [:]
    @State private var resolutions: [String: String] = [:]
    @State private var errors: [String: String] = [:]
    private let groups: [(String, [String])] = [
        ("YOLO26n-sem", ["semn640","semn512","semn256"]),
        ("YOLO26m-sem", ["semm640","semm512","semm256"]),
        ("YOLO26s-sem · Original", ["sems640","sems512","sems256"]),
        ("YOLO26s-sem · Fine-tuned", ["semft640","semft512","semft256"]),
        ("YOLOPv2", ["full640","full512","full256"]),
        ("YOLOPv2 · Cropped", ["crop256","crop192","crop320"])
    ]
    var body: some View {
        VStack {
            HStack {
                Button("Benchmark 200 frames") { start() }.disabled(process != nil || busy || dataset.isEmpty)
                Stepper("Fine-tune frames: \(fineTuneCount)", value: $fineTuneCount, in: 200...2000, step: 200).disabled(process != nil)
                Button("Fine-tune detector") { start(fineTune: true) }.disabled(process != nil || busy || dataset.isEmpty)
                Button("Stop") { process?.terminate() }.disabled(process == nil)
                Toggle("Follow newest", isOn: $automatic).onChange(of: automatic) { value in if value { selected = max(0,latest) } }
                Button("Previous") { automatic = false; selected -= 1 }.disabled(selected <= 0)
                Button("Next") { automatic = false; selected += 1 }.disabled(selected >= latest)
                Text("\(latest < 0 ? 0 : selected+1) / \(total)")
            }
            Text(status).font(.caption)
            ProgressView(value: Double(max(0,latest+1)), total: Double(max(1,total)))
            if fineTuning {
                Text(teacherStatus).font(.headline)
                HStack(alignment: .top) {
                    ForEach(["cityscapes","segformer","mapillary","agreement"], id: \.self) { name in
                        VStack {
                            Text(name == "agreement" ? "Road agreement" : name.capitalized).font(.caption.bold())
                            if !teacherFolder.isEmpty, let image = NSImage(contentsOfFile: URL(fileURLWithPath: teacherFolder).appendingPathComponent(name + ".png").path) {
                                Image(nsImage: image).resizable().interpolation(.none).scaledToFit()
                            } else { Text("Waiting for preview").font(.caption) }
                        }.frame(maxWidth: .infinity)
                    }
                }
                Text("Green: Cityscapes · Red: SegFormer · Blue: Mapillary · White: all three").font(.caption)
                Spacer()
            } else {
            GeometryReader { geometry in
                let cellWidth = max(80, (geometry.size.width - 48) / 6)
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(0..<((groups.count + 1) / 2), id: \.self) { row in
                            HStack(alignment: .top, spacing: 8) {
                                ForEach((row * 2)..<min(row * 2 + 2, groups.count), id: \.self) { index in
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text(groups[index].0).font(.subheadline.bold())
                                        HStack(alignment: .top, spacing: 4) {
                                            ForEach(groups[index].1, id: \.self) { name in
                                                preview(name, title: columnTitle(name), width: cellWidth)
                                            }
                                        }
                                    }
                                }

                            }
                        }
                        preview("original", title: "Original frame", width: cellWidth)
                    }.padding(4)
                }
            }
            }
        }.padding().onDisappear { process?.terminate() }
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
            Text(title).font(.caption.bold())
            if let stat = stats[name], let ms = stat["mean_ms"], let fps = stat["fps"], let p95 = stat["p95_ms"] {
                Text(String(format: "%.1f ms · %.1f FPS", ms, fps)).font(.caption2)
                    .help(String(format: "Mean %.1f ms · p95 %.1f ms · %.1f FPS", ms, p95, fps))
            }
            if let error = errors[name] {
                Text(error).font(.caption).foregroundStyle(.red)
            }
            if latest >= 0, let image = NSImage(contentsOfFile: URL(fileURLWithPath: folder).appendingPathComponent(String(format: "%04d", selected)).appendingPathComponent(name + ".jpg").path) {
                Image(nsImage: image).resizable().scaledToFit()
            } else {
                Text("No result").frame(maxWidth: .infinity, minHeight: 100)
            }
        }.frame(width: width, alignment: .leading)
    }

    private func start(fineTune: Bool = false) {
        fineTuning = fineTune
        teacherFolder = ""; teacherStatus = ""
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let dir = URL(fileURLWithPath: output).appendingPathComponent("detector-benchmarks").appendingPathComponent(UUID().uuidString)
        folder = dir.path; latest = -1; selected = 0; stats = [:]; errors = [:]; resolutions = [:]; automatic = true
        let p = Process()
        p.executableURL = URL(fileURLWithPath: python == ".venv/bin/python" ? root.appendingPathComponent(python).path : python)
        p.currentDirectoryURL = root
        p.arguments = ["-u",root.appendingPathComponent("training/detector_benchmark.py").path,"--dataset",dataset,"--output",folder,"--confidence",String(confidence),"--fine-tuned-root",URL(fileURLWithPath: output).deletingLastPathComponent().appendingPathComponent("detector-fine-tuning").path]
        if fineTune {
            p.arguments = ["-u", root.appendingPathComponent("training/fine_tune_detector.py").path, "--dataset", dataset, "--output", URL(fileURLWithPath: output).deletingLastPathComponent().appendingPathComponent("detector-fine-tuning").path, "--count", String(fineTuneCount)]
        }
        let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
        process = p; status = "Loading models…"
        p.terminationHandler = { finished in DispatchQueue.main.async { process = nil; status = "Finished (exit \(finished.terminationStatus))" } }
        DispatchQueue.global(qos: .userInitiated).async {
            var pending = Data()
            while true {
                let data = pipe.fileHandleForReading.availableData
                if data.isEmpty { break }
                pending.append(data)
                while let end = pending.firstIndex(of: 10) {
                    let line = Data(pending[..<end]); pending.removeSubrange(...end)
                    if let event = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                        DispatchQueue.main.async {
                            if let path = event["teacher_preview"] as? String {
                                teacherFolder = path
                                let scores = (event["road_iou"] as? [Double] ?? []).map { String(format: "%.1f%%", $0 * 100) }.joined(separator: " / ")
                                teacherStatus = ((event["accepted"] as? Bool ?? false) ? "Passed" : "Rejected") + " · Road IoU: " + scores
                            } else if let i = event["index"] as? Int {
                                latest = i; total = event["total"] as? Int ?? 200
                                if automatic { selected = i }
                                resolutions = event["resolutions"] as? [String:String] ?? [:]
                                stats = event["stats"] as? [String:[String:Double]] ?? [:]
                                errors = event["errors"] as? [String:String] ?? [:]
                                status = "Compared \(i+1) / \(total)"
                            } else if let message = event["message"] as? String { status = message }
                        }
                    } else if fineTune, let message = String(data: line, encoding: .utf8), !message.isEmpty {
                        DispatchQueue.main.async { status = message }
                    }
                }
            }
        }
        do { try p.run() } catch { process = nil; status = error.localizedDescription; try? pipe.fileHandleForWriting.close() }
    }
}
