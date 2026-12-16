import SwiftUI
import AppKit

struct DetectorBenchmarkView: View {
    let dataset: String
    let output: String
    let python: String
    let confidence: Double
    let busy: Bool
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
    private let names = ["original","full640","full512","full256","crop256","crop192","crop320","semn640","semn512","semn256","sems640","sems512","sems256","semm640","semm512","semm256"]
    var body: some View {
        VStack {
            HStack {
                Button("Benchmark 200 frames") { start() }.disabled(process != nil || busy || dataset.isEmpty)
                Button("Stop") { process?.terminate() }.disabled(process == nil)
                Toggle("Follow newest", isOn: $automatic).onChange(of: automatic) { value in if value { selected = max(0,latest) } }
                Button("Previous") { automatic = false; selected -= 1 }.disabled(selected <= 0)
                Button("Next") { automatic = false; selected += 1 }.disabled(selected >= latest)
                Text("\(latest < 0 ? 0 : selected+1) / \(total)")
            }
            Text(status).font(.caption)
            ProgressView(value: Double(max(0,latest+1)), total: Double(max(1,total)))
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 280))]) {
                    ForEach(names,id: \.self) { name in
                        VStack(alignment: .leading) {
                            Text(["original":"Original","full640":"YOLOPv2 · Full 640","full512":"YOLOPv2 · Full 512","full256":"YOLOPv2 · Full 256","crop256":"YOLOPv2 · Crop 256 square","crop192":"YOLOPv2 · Crop 256 × 192","crop320":"YOLOPv2 · Crop 320 × 224","semn640":"YOLO26n-sem · 640","semn512":"YOLO26n-sem · 512","semn256":"YOLO26n-sem · 256","sems640":"YOLO26s-sem · 640","sems512":"YOLO26s-sem · 512","sems256":"YOLO26s-sem · 256","semm640":"YOLO26m-sem · 640","semm512":"YOLO26m-sem · 512","semm256":"YOLO26m-sem · 256"][name] ?? name).font(.headline)
                            if let resolution = resolutions[name] { Text(resolution).font(.subheadline).foregroundStyle(.secondary) }
                            if let stat = stats[name], let ms = stat["mean_ms"], let fps = stat["fps"], let p95 = stat["p95_ms"] {
                                Text(String(format: "%.1f ms mean · %.1f ms p95 · %.1f FPS",ms,p95,fps)).font(.caption)
                            }
                            if let error = errors[name] { Text(error).font(.caption).foregroundStyle(.red) }
                            if latest >= 0, let image = NSImage(contentsOfFile: URL(fileURLWithPath: folder).appendingPathComponent(String(format:"%04d",selected)).appendingPathComponent(name+".jpg").path) {
                                Image(nsImage: image).resizable().scaledToFit()
                            } else { Text("No result").frame(minHeight: 100) }
                        }.padding(6)
                    }
                }
            }
        }.padding().onDisappear { process?.terminate() }
    }
    private func start() {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let dir = URL(fileURLWithPath: output).appendingPathComponent("detector-benchmarks").appendingPathComponent(UUID().uuidString)
        folder = dir.path; latest = -1; selected = 0; stats = [:]; errors = [:]; resolutions = [:]; automatic = true
        let p = Process()
        p.executableURL = URL(fileURLWithPath: python == ".venv/bin/python" ? root.appendingPathComponent(python).path : python)
        p.currentDirectoryURL = root
        p.arguments = ["-u",root.appendingPathComponent("training/detector_benchmark.py").path,"--dataset",dataset,"--output",folder,"--confidence",String(confidence)]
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
                            if let i = event["index"] as? Int {
                                latest = i; total = event["total"] as? Int ?? 200
                                if automatic { selected = i }
                                resolutions = event["resolutions"] as? [String:String] ?? [:]
                                stats = event["stats"] as? [String:[String:Double]] ?? [:]
                                errors = event["errors"] as? [String:String] ?? [:]
                                status = "Compared \(i+1) / \(total)"
                            } else if let message = event["message"] as? String { status = message }
                        }
                    }
                }
            }
        }
        do { try p.run() } catch { process = nil; status = error.localizedDescription; try? pipe.fileHandleForWriting.close() }
    }
}
