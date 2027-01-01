import SwiftUI
#if os(iOS)
import UIKit
#endif
#if os(macOS)
import AppKit
import Foundation
import CoreGraphics
import CoreText
import ImageIO
import UniformTypeIdentifiers

// Serial, bounded, best-effort EpochSignal transport. Never waits on network
// from the training worker or main actor.
private final class NativeEpochSignal: @unchecked Sendable {
    private let queue = DispatchQueue(label: "GameAINet.native.epochsignal")
    private let slots = DispatchSemaphore(value: 32)
    private let session: URLSession
    private let base: URL
    private let token: String
    private let identity: [String: String]
    private let target: Int
    private var timer: DispatchSourceTimer?

    init?(url: String, project: String, version: String, token: String, target: Int) {
        guard let base = URL(string: url), base.scheme == "https", base.host != nil,
              !token.isEmpty, !token.contains("\r"), !token.contains("\n"),
              [project, version].allSatisfy({ $0.range(of: "^[a-zA-Z0-9_-]+$", options: .regularExpression) != nil }) else { return nil }
        self.base = base.appendingPathComponent("training").appendingPathComponent("api")
        self.token = token
        self.identity = ["project": project, "version": version]
        self.target = target
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 10
        config.timeoutIntervalForResource = 12
        self.session = URLSession(configuration: config)
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: .seconds(60))
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            self.enqueue("heartbeat", fields: self.identity)
        }
        self.timer = timer
        timer.resume()
    }

    // Render on the upload queue, without SwiftUI or main-thread drawing.
    struct RunIdentity: Codable {
        let project: String
        let version: String
    }

    static func runIdentity(directory: URL, resume: Bool, project: String, version: String) throws -> RunIdentity {
        let file = directory.appendingPathComponent("epochsignal-identity.json")
        if resume, FileManager.default.fileExists(atPath: file.path) {
            return try JSONDecoder().decode(RunIdentity.self, from: Data(contentsOf: file))
        }
        let identity = RunIdentity(project: project, version: version)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONEncoder().encode(identity).write(to: file, options: .atomic)
        return identity
    }

    private static func plot(_ history: [ClassifierEpoch]) -> Data? {
        guard !history.isEmpty, let context = CGContext(data: nil, width: 1200, height: 800,
            bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        context.setFillColor(CGColor(gray: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 1200, height: 800))
        func label(_ text: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat = 18) {
            let attributes: [NSAttributedString.Key: Any] = [
                NSAttributedString.Key(kCTFontAttributeName as String): CTFontCreateWithName("Helvetica" as CFString, size, nil),
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(gray: 0.15, alpha: 1)]
            let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: attributes))
            context.textPosition = CGPoint(x: x, y: y)
            CTLineDraw(line, context)
        }
        let first = history.map(\.epoch).min() ?? 1
        let last = history.map(\.epoch).max() ?? first
        let blue = CGColor(red: 0.12, green: 0.35, blue: 0.8, alpha: 1)
        let orange = CGColor(red: 0.85, green: 0.35, blue: 0.08, alpha: 1)
        func panel(_ title: String, y: CGFloat, series: [(String, CGColor, [(Int, Double)])], maximum: Double) {
            let x: CGFloat = 100, w: CGFloat = 1040, h: CGFloat = 245
            label(title, x, y+h+40, 24)
            for i in 0...4 {
                let fraction = CGFloat(i)/4
                let gy = y+h*fraction
                context.setStrokeColor(CGColor(gray: 0.85, alpha: 1))
                context.setLineWidth(1)
                context.move(to: CGPoint(x: x, y: gy))
                context.addLine(to: CGPoint(x: x+w, y: gy))
                context.strokePath()
                label(String(format: "%.3g", maximum*Double(fraction)), 12, gy-5)
                let epoch = first + Int((Double(last-first)*Double(i)/4).rounded())
                label(String(epoch), x+w*fraction-8, y-24)
            }
            label("Epoch", x+w/2-20, y-47)
            for (index, item) in series.enumerated() {
                let (name, color, values) = item
                let legendX = x+CGFloat(index)*240
                context.setFillColor(color)
                context.fill(CGRect(x: legendX, y: y+h+12, width: 18, height: 5))
                label(name, legendX+25, y+h+8)
                context.setStrokeColor(color)
                context.setLineWidth(2.5)
                var started = false
                for (epoch, value) in values where value.isFinite {
                    let px = x+w*CGFloat(epoch-first)/CGFloat(max(1,last-first))
                    let py = y+h*CGFloat(max(0,min(1,value/maximum)))
                    let p = CGPoint(x: px, y: py)
                    if started { context.addLine(to: p) } else { context.move(to: p); started = true }
                }
                context.strokePath()
                if values.count == 1, let (epoch, value) = values.first, value.isFinite {
                    context.fillEllipse(in: CGRect(x: x+w*CGFloat(epoch-first)/CGFloat(max(1,last-first))-4,
                        y: y+h*CGFloat(max(0,min(1,value/maximum)))-4, width: 8, height: 8))
                }
            }
        }
        let train = history.map { ($0.epoch, $0.train) }
        let validation = history.map { ($0.epoch, $0.validation) }
        let accuracy = history.compactMap { point in point.accuracy.map { (point.epoch, $0) } }
        let maximum = max(0.000001, (train+validation).map { $0.1 }.filter { $0.isFinite }.max() ?? 1)
        panel("Training and validation loss", y: 460, series: [("Training", blue, train), ("Validation", orange, validation)], maximum: maximum)
        if !accuracy.isEmpty {
            panel("Validation accuracy", y: 80, series: [("Accuracy", blue, accuracy)], maximum: 1)
        } else {
            label("Validation accuracy unavailable for this run", 100, 240, 22)
        }
        guard let image = context.makeImage() else { return nil }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data as CFMutableData, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return data as Data
    }

    private func enqueue(_ endpoint: String, fields: [String: String], history: [ClassifierEpoch] = []) {
        guard slots.wait(timeout: .now()) == .success else { return }
        queue.async { [self] in
            defer { slots.signal() }
            let boundary = "epochsignal-" + UUID().uuidString
            var body = Data()
            for (key, value) in fields {
                body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(key)\"\r\n\r\n\(value)\r\n".utf8))
            }
            if let png = Self.plot(history) {
                body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"plots\"; filename=\"training-history.png\"\r\nContent-Type: image/png\r\n\r\n".utf8))
                body.append(png)
                body.append(Data("\r\n".utf8))
            }
            body.append(Data("--\(boundary)--\r\n".utf8))
            var request = URLRequest(url: base.appendingPathComponent(endpoint).appendingPathComponent(""))
            request.httpMethod = "POST"
            request.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
            request.setValue("multipart/form-data; boundary=" + boundary, forHTTPHeaderField: "Content-Type")
            request.httpBody = body
            let done = DispatchSemaphore(value: 0)
            let task = session.dataTask(with: request) { _, response, error in
                defer { done.signal() }
                if error != nil || (response as? HTTPURLResponse).map({ !(200..<300).contains($0.statusCode) }) != false {
                    NSLog("EpochSignal native upload failed; training continues")
                }
            }
            task.resume()
            if done.wait(timeout: .now() + 13) == .timedOut { task.cancel() }
        }
    }

    func update(epoch: Int, metrics: [String: Double] = [:], status: String = "running", reset: Bool = false, history: [ClassifierEpoch] = []) {
        let finite = metrics.filter { $0.value.isFinite }
        guard let data = try? JSONSerialization.data(withJSONObject: finite),
              let json = String(data: data, encoding: .utf8) else { return }
        var fields = identity
        fields["epoch"] = String(epoch)
        fields["metrics"] = json
        fields["status"] = status
        fields["target_epochs"] = String(target)
        if reset { fields["reset"] = "true" }
        enqueue("update", fields: fields, history: history)
    }

    func finish(epoch: Int, status: String) {
        timer?.cancel()
        timer = nil
        update(epoch: epoch, status: status)
        queue.async { [self] in session.finishTasksAndInvalidate() }
    }
}


// Deliberately separate from TrainingController: never modifies the advanced model
// configuration, image checkpoints, or trainer's running process.
struct ClassifierEpoch: Identifiable, Codable, Sendable {
    var id: Int { epoch }
    let epoch: Int
    let train: Double
    let validation: Double
    let accuracy: Double?
}

@MainActor
final class MLPTrainingController: ObservableObject {
    @Published var flipProbability = UserDefaults.standard.double(forKey: "GameAINet.flip.probability") { didSet { UserDefaults.standard.set(flipProbability, forKey: "GameAINet.flip.probability") } }
    @Published var flipLeft = UserDefaults.standard.string(forKey: "GameAINet.flip.left") ?? "123" { didSet { UserDefaults.standard.set(flipLeft, forKey: "GameAINet.flip.left") } }
    @Published var flipRight = UserDefaults.standard.string(forKey: "GameAINet.flip.right") ?? "124" { didSet { UserDefaults.standard.set(flipRight, forKey: "GameAINet.flip.right") } }
    @Published var detector = UserDefaults.standard.string(forKey: "GameAINet.mlp.detector.v2") ?? "yolo26roadft" {
        didSet { UserDefaults.standard.set(detector, forKey: "GameAINet.mlp.detector.v2") }
    }
    @Published var customWeights = UserDefaults.standard.string(forKey: "GameAINet.mlp.weights") ?? "" {
        didSet { UserDefaults.standard.set(customWeights, forKey: "GameAINet.mlp.weights") }
    }
    @Published var confidence = UserDefaults.standard.object(forKey: "GameAINet.mlp.confidence") as? Double ?? 0.25 {
        didSet { UserDefaults.standard.set(confidence, forKey: "GameAINet.mlp.confidence") }
    }
    @Published var keys = UserDefaults.standard.string(forKey: "GameAINet.mlp.keys") ?? "126,125,123,124,49" {
        didSet { UserDefaults.standard.set(keys, forKey: "GameAINet.mlp.keys") }
    }
    @Published var hidden = UserDefaults.standard.string(forKey: "GameAINet.mlp.hidden") ?? "256,128" {
        didSet { UserDefaults.standard.set(hidden, forKey: "GameAINet.mlp.hidden") }
    }
    @Published var dropout = UserDefaults.standard.object(forKey: "GameAINet.mlp.dropout") as? Double ?? 0.1 {
        didSet { UserDefaults.standard.set(dropout, forKey: "GameAINet.mlp.dropout") }
    }
    @Published var epochs = UserDefaults.standard.object(forKey: "GameAINet.mlp.epochs") as? Int ?? 20 {
        didSet { UserDefaults.standard.set(epochs, forKey: "GameAINet.mlp.epochs") }
    }
    @Published var batch = UserDefaults.standard.object(forKey: "GameAINet.mlp.batch") as? Int ?? 128 {
        didSet { UserDefaults.standard.set(batch, forKey: "GameAINet.mlp.batch") }
    }
    @Published var learningRate = UserDefaults.standard.object(forKey: "GameAINet.mlp.lr") as? Double ?? 0.001 {
        didSet { UserDefaults.standard.set(learningRate, forKey: "GameAINet.mlp.lr") }
    }
    @Published var detectionWorkers = UserDefaults.standard.object(forKey: "GameAINet.mlp.workers") as? Int ?? 20 {
        didSet { UserDefaults.standard.set(detectionWorkers, forKey: "GameAINet.mlp.workers") }
    }
    @Published var detectionBatch = UserDefaults.standard.object(forKey: "GameAINet.mlp.detectBatch") as? Int ?? 64 {
        didSet { UserDefaults.standard.set(detectionBatch, forKey: "GameAINet.mlp.detectBatch") }
    }
    @Published var simpleBackbone = UserDefaults.standard.string(forKey: "GameAINet.simple.backbone") ?? "mobilenet" {
        didSet { UserDefaults.standard.set(simpleBackbone, forKey: "GameAINet.simple.backbone") }
    }
    @Published var simpleIncludeNone = UserDefaults.standard.object(forKey: "GameAINet.simple.includeNone") as? Bool ?? true {
        didSet { UserDefaults.standard.set(simpleIncludeNone, forKey: "GameAINet.simple.includeNone") }
    }
    @Published var simpleSimultaneous = UserDefaults.standard.object(forKey: "GameAINet.simple.simultaneous") as? Bool ?? true {
        didSet { UserDefaults.standard.set(simpleSimultaneous, forKey: "GameAINet.simple.simultaneous") }
    }
    @Published var mlpSimultaneous = UserDefaults.standard.object(forKey: "GameAINet.mlp.simultaneous") as? Bool ?? true {
        didSet { UserDefaults.standard.set(mlpSimultaneous, forKey: "GameAINet.mlp.simultaneous") }
    }
    @Published var simplePretrained = UserDefaults.standard.object(forKey: "GameAINet.simple.pretrained") as? Bool ?? true {
        didSet { UserDefaults.standard.set(simplePretrained, forKey: "GameAINet.simple.pretrained") }
    }
    @Published var simpleFreeze = UserDefaults.standard.object(forKey: "GameAINet.simple.freeze") as? Bool ?? false {
        didSet { UserDefaults.standard.set(simpleFreeze, forKey: "GameAINet.simple.freeze") }
    }
    @Published var simpleEpochs = UserDefaults.standard.object(forKey: "GameAINet.simple.epochs") as? Int ?? 20 {
        didSet { UserDefaults.standard.set(simpleEpochs, forKey: "GameAINet.simple.epochs") }
    }
    @Published var simpleBatch = UserDefaults.standard.object(forKey: "GameAINet.simple.batch") as? Int ?? 32 {
        didSet { UserDefaults.standard.set(simpleBatch, forKey: "GameAINet.simple.batch") }
    }
    @Published var simpleLR = UserDefaults.standard.object(forKey: "GameAINet.simple.lr") as? Double ?? 0.001 {
        didSet { UserDefaults.standard.set(simpleLR, forKey: "GameAINet.simple.lr") }
    }
    @Published var simpleBalance = UserDefaults.standard.object(forKey: "GameAINet.simple.balance") as? Bool ?? true {
        didSet { UserDefaults.standard.set(simpleBalance, forKey: "GameAINet.simple.balance") }
    }
    @Published var simpleBalanceTop = UserDefaults.standard.object(forKey: "GameAINet.simple.balanceTop") as? Int ?? 4 {
        didSet { UserDefaults.standard.set(simpleBalanceTop, forKey: "GameAINet.simple.balanceTop") }
    }
    @Published var selectedSimpleKeys: Set<Int>? = (UserDefaults.standard.array(forKey: "GameAINet.simple.selectedKeys") as? [Int]).map { Set($0) } {
        didSet {
            if let keys = selectedSimpleKeys {
                UserDefaults.standard.set(keys.sorted(), forKey: "GameAINet.simple.selectedKeys")
            } else {
                UserDefaults.standard.removeObject(forKey: "GameAINet.simple.selectedKeys")
            }
        }
    }
    @Published var simpleSelectionDataset: String? = UserDefaults.standard.string(forKey: "GameAINet.simple.selectionDataset") {
        didSet {
            UserDefaults.standard.set(simpleSelectionDataset, forKey: "GameAINet.simple.selectionDataset")
        }
    }
    @Published private(set) var distributionKeys: [Int] = []
    @Published private(set) var distributions: [String: [Double]] = [:]
    @Published private(set) var vocabularyKeys: [Int] = []
    @Published private(set) var excludedKeys: [Int] = []
    private var simpleRun = false
    @Published private(set) var points: [ClassifierEpoch] = []
    @Published private(set) var currentEpoch = 0
    @Published private(set) var targetEpoch = 0
    @Published private(set) var phase = "preprocess"
    @Published private(set) var preprocessCompleted = 0
    @Published private(set) var preprocessTotal = 0
    @Published private(set) var preprocessFPS = 0.0
    @Published private(set) var preprocessElapsed = 0.0
    var preprocessETA: Double? { preprocessFPS > 0 ? Double(max(0, preprocessTotal - preprocessCompleted)) / preprocessFPS : nil }
    @Published private(set) var phaseProgress = 0.0
    @Published private(set) var epochETA: Double?
    @Published private(set) var totalETA: Double?
    private var epochStarted = Date()
    private var trainingStarted = Date()
    private var trainingSleepActivity: NSObjectProtocol?
    @Published private(set) var running = false {
        didSet {
            #if os(macOS)
            if running {
                if trainingSleepActivity == nil {
                    trainingSleepActivity = ProcessInfo.processInfo.beginActivity(
                        options: [.userInitiated, .idleSystemSleepDisabled],
                        reason: "GameAINet model training")
                }
            } else if let activity = trainingSleepActivity {
                ProcessInfo.processInfo.endActivity(activity)
                trainingSleepActivity = nil
            }
            #endif
        }
    }
    @Published private(set) var status = "Ready"
    @Published private(set) var progress = 0.0
    @Published private(set) var trainLoss: Double?
    @Published private(set) var validationLoss: Double?
    @Published private(set) var validationAccuracy: Double?
    @Published private(set) var lines: [String] = []
    @Published private(set) var previews: [String] = []
    @Published private(set) var predictionPreview: String?

    private var process: Process?
    private var pipe: Pipe?
    private var buffer = Data()

    func start(command: String, dataset: String, output: String, python: String, simple: Bool = false, monitor: TrainingController, forcePreprocess: Bool = false) {
        #if canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
        if simple && command == "train" &&
            UserDefaults.standard.string(forKey: "GameAINet.training.backend") == "mlx" {
            startNativeVision(dataset: dataset, output: output, monitor: monitor)
            return
        }
        #endif

        guard !running else { return }
        guard !dataset.isEmpty && !output.isEmpty else {
            status = "Choose a recording dataset and an output directory."
            return
        }
        if simple && command == "train" && simpleBackbone == "native-baseline-v1" &&
            UserDefaults.standard.string(forKey: "GameAINet.training.backend") != "mlx" {
            status = "Native CNN baseline requires MLX backend. Choose a PyTorch encoder or switch backend."
            return
        }
        if !simple {
        guard let codes = parseCodes(keys), (codes.count == 4 || codes.count == 5) else {
            status = "Enter four or five distinct macOS keycodes separated by commas."
            return
        }
        guard !hidden.split(separator: ",").isEmpty,
              hidden.split(separator: ",").allSatisfy({ part in
                  guard let size = Int(part.trimmingCharacters(in: .whitespaces)) else { return false }
                  return (1...2048).contains(size)
              }),
              (0..<1).contains(dropout), learningRate > 0 else {
            status = "Invalid MLP hidden layer sizes, dropout, or learning rate."
            return
        }
        }
        let nativeRequested = !simple && command == "train" &&
            UserDefaults.standard.string(forKey: "GameAINet.training.backend") == "mlx"
        let nativeCache = nativeRequested ? URL(fileURLWithPath: output).appendingPathComponent("mlx-cache-" + UUID().uuidString) : nil
        let nativeResume = nativeRequested && monitor.resumeTraining
        resumeMonitor = monitor
        resumeCheckpointPath = URL(fileURLWithPath: output).appendingPathComponent(simple ? "simple" : "mlp").appendingPathComponent("latest.pt").path
        autoResumePending = command == "train" && !monitor.resumeTraining
        simpleRun = simple
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let script = root.appendingPathComponent(simple ? "training/simple_vision.py" : "training/mlp_pipeline.py")
        guard FileManager.default.fileExists(atPath: script.path) else {
            status = "Missing script: \(script.path)"
            return
        }
        let interpreter = python == ".venv/bin/python"
            ? root.appendingPathComponent(".venv/bin/python").path : python
        guard FileManager.default.isExecutableFile(atPath: interpreter) else {
            status = "Python executable not found. Run bash training/setup.sh and install training/mlp-requirements.txt."
            return
        }
        let worker = Process()
        let outputPipe = Pipe()
        worker.executableURL = URL(fileURLWithPath: interpreter)
        worker.arguments = ["-u", script.path, nativeRequested ? "prepare" : command,
                            "--dataset", dataset, "--output", output,
                            "--detector", detector, "--confidence", String(confidence),
                            "--keys", keys, "--hidden", hidden,
                            "--epochs", String(epochs), "--batch", String(batch),
                            "--lr", String(learningRate), "--dropout", String(dropout),
                            "--workers", String(detectionWorkers), "--detect-batch", String(detectionBatch)]
        if simple {
            worker.arguments = ["-u", script.path, command, "--dataset", dataset, "--output", output,
                                "--backbone", simpleBackbone, "--epochs", String(simpleEpochs),
                                "--batch", String(simpleBatch), "--lr", String(simpleLR)]
            if let keys = selectedSimpleKeys { worker.arguments?.append(contentsOf: ["--keys", keys.sorted().map(String.init).joined(separator: ",")]) }
            worker.arguments?.append(contentsOf: ["--max-control-samples", String(UserDefaults.standard.integer(forKey: "GameAINet.simple.maxControlSamples"))])
            if simpleBalance { worker.arguments?.append(contentsOf: ["--balance", "--balance-top", String(simpleBalanceTop)]) }
            if command == "train" {
                worker.arguments?.append(contentsOf: ["--prefetch-workers", String(monitor.prefetchWorkers),
                    "--prefetch-steps", String(monitor.prefetchSteps),
                    "--training-cache-gib", String(max(0, monitor.totalCacheGiB - monitor.validationCacheGiB)),
                    "--validation-cache-gib", String(min(monitor.totalCacheGiB, monitor.validationCacheGiB))])
            }
            if command == "train" && monitor.colorAugmentation {
                worker.arguments?.append(contentsOf: ["--color-augmentation",
                    "--brightness", String(monitor.brightnessAugmentation),
                    "--contrast", String(monitor.contrastAugmentation),
                    "--saturation", String(monitor.saturationAugmentation),
                    "--sharpness", String(monitor.sharpnessAugmentation),
                    "--hue", String(monitor.hueAugmentation)])
            }
            if simplePretrained { worker.arguments?.append("--pretrained") }
            if simpleFreeze { worker.arguments?.append("--freeze") }
        } else if detector == "custom" { worker.arguments?.append(contentsOf: ["--weights", customWeights]) }
        if !simple && forcePreprocess { worker.arguments?.append("--force") }
        let simultaneous = UserDefaults.standard.object(forKey: "GameAINet.simple.simultaneous") as? Bool ?? true
        let includeNone = UserDefaults.standard.object(forKey: "GameAINet.simple.includeNone") as? Bool ?? true
        if !simultaneous {
            worker.arguments?.append("--single-action")
            if !includeNone { worker.arguments?.append("--force-key") }
        }
        if command == "train" && monitor.colorAugmentation && flipProbability > 0 {
            let roles = keys.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            let left = !simple && roles.count >= 4 ? roles[2] : flipLeft
            let right = !simple && roles.count >= 4 ? roles[3] : flipRight
            worker.arguments?.append(contentsOf: ["--horizontal-flip", String(flipProbability), "--flip-left", left, "--flip-right", right])
        }
        if command == "train" && !nativeRequested {
            if monitor.resumeTraining {
                worker.arguments?.append("--resume")
            } else if monitor.initializationMode == "full" {
                worker.arguments?.append(contentsOf: ["--init-checkpoint", monitor.initializationCheckpoint])
            }
        }
        if command == "train", !monitor.epochSignalURL.isEmpty {
            worker.arguments?.append(contentsOf: ["--epochsignal-url", monitor.epochSignalURL,
                "--epochsignal-project", monitor.epochSignalProject,
                "--epochsignal-version", monitor.epochSignalVersion])
            var environment = ProcessInfo.processInfo.environment
            environment["EPOCHSIGNAL_TOKEN"] = monitor.epochSignalToken
            worker.environment = environment
        }
        if let nativeCache {
            worker.arguments?.append(contentsOf: ["--mlx-export", nativeCache.path])
        }
        worker.standardOutput = outputPipe
        worker.standardError = outputPipe
        process = worker
        pipe = outputPipe
        buffer = Data()
        progress = 0
        if command == "train" && monitor.resumeTraining { restoreMetrics(output: output, simple: simple) } else { points = [] }
        distributionKeys = []
        distributions = [:]
        currentEpoch = 0
        targetEpoch = command == "prepare" ? 0 : (simple ? simpleEpochs : epochs)
        phase = "preprocess"
        preprocessCompleted = 0
        preprocessTotal = 0
        preprocessFPS = 0
        preprocessElapsed = 0
        phaseProgress = 0
        epochETA = nil
        totalETA = nil
        trainingStarted = Date()
        epochStarted = Date()
        lines = []
        if !simple { previews = [] }
        trainLoss = nil
        validationLoss = nil
        validationAccuracy = nil
        do {
            try worker.run()
            running = true
            status = simple ? "Preparing next-frame labels / training classifier…" : (command == "prepare" ? "Preprocessing YOLO features…" : "Preprocessing and training MLP…")
            outputPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let bytes = handle.availableData
                guard !bytes.isEmpty else { return }
                Task { @MainActor in self?.consume(bytes) }
            }
            worker.terminationHandler = { [weak self] finished in
                Task { @MainActor in
                    self?.pipe?.fileHandleForReading.readabilityHandler = nil
                    self?.running = false
                    self?.status = finished.terminationStatus == 0 ? "Completed" :
                        "Stopped (exit \(finished.terminationStatus)); see process output"
                    self?.process = nil
                    if let nativeCache {
                        #if canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
                        if finished.terminationStatus == 0 {
                            self?.startNativeMLP(cache: nativeCache, output: URL(fileURLWithPath: output), removeCacheAfterRun: true, resume: nativeResume)
                        } else {
                            try? FileManager.default.removeItem(at: nativeCache)
                        }
                        #else
                        self?.status = "MLX is unavailable in this build"
                        try? FileManager.default.removeItem(at: nativeCache)
                        #endif
                    }
                }
            }
        } catch {
            process = nil
            status = "Could not launch Python: \(error.localizedDescription)"
        }
    }

    func restoreMetrics(output: String, simple: Bool) {
        let path = URL(fileURLWithPath: output).appendingPathComponent(simple ? "simple" : "mlp").appendingPathComponent("metrics.csv")
        guard !output.isEmpty, let content = try? String(contentsOf: path, encoding: .utf8) else { points = []; return }
        points = content.split(whereSeparator: \.isNewline).dropFirst().compactMap { line in
            let columns = line.split(separator: ",")
            guard columns.count >= 4, let epoch = Int(columns[0]), let train = Double(columns[1]), let val = Double(columns[2]) else { return nil }
            return ClassifierEpoch(epoch: epoch, train: train, validation: val, accuracy: Double(columns[3]))
        }
    }

    private func parseCodes(_ text: String) -> [Int]? {
        let parts = text.split(separator: ",", omittingEmptySubsequences: false)
        let parsed = parts.compactMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
        guard parsed.count == parts.count, (4...5).contains(parsed.count),
              Set(parsed).count == parsed.count,
              parsed.allSatisfy({ (0..<256).contains($0) }) else { return nil }
        return parsed
    }

    private weak var resumeMonitor: TrainingController?
    private var resumeCheckpointPath = ""
    private var autoResumePending = false

    private func consume(_ data: Data) {
        buffer.append(data)
        while let boundary = buffer.firstIndex(of: 10) {
            let item = Data(buffer.prefix(upTo: boundary))
            buffer.removeSubrange(...boundary)
            let message = String(decoding: item, as: UTF8.self)
            guard !message.isEmpty else { continue }
            if let json = try? JSONSerialization.jsonObject(with: item) as? [String: Any] {
                switch json["kind"] as? String {
                case "progress":
                    let count = json["completed"] as? Double ?? Double(json["completed"] as? Int ?? 0)
                    let total = json["total"] as? Double ?? Double(json["total"] as? Int ?? 1)
                    phase = "preprocess"
                    phaseProgress = min(1, count / max(1, total))
                    if targetEpoch == 0 { progress = phaseProgress }
                    let fps = json["fps"] as? Double ?? 0
                    preprocessCompleted = Int(count)
                    preprocessTotal = Int(total)
                    preprocessFPS = fps
                    preprocessElapsed = json["elapsed"] as? Double ?? 0
                    status = "Preprocessing YOLO: \(Int(count)) / \(Int(total)) frames · \(String(format: "%.1f", fps)) FPS"
                case "batch":
                    let epoch = json["epoch"] as? Int ?? 1
                    let nextPhase = json["phase"] as? String ?? "train"
                    if phase == "preprocess" { trainingStarted = Date() }
                    if epoch != currentEpoch || nextPhase != phase { epochStarted = Date() }
                    currentEpoch = epoch
                    phase = nextPhase
                    let completed = json["completed"] as? Int ?? 0
                    let total = json["total"] as? Int ?? 1
                    phaseProgress = min(1, Double(completed) / Double(max(1,total)))
                    let elapsed = Date().timeIntervalSince(epochStarted)
                    epochETA = completed > 0 ? elapsed * Double(max(0,total-completed)) / Double(completed) : nil
                    status = "Epoch \(epoch)/\(targetEpoch) · \(phase)"
                case "epoch":
                    let current = json["epoch"] as? Int ?? 0
                    if autoResumePending && current > 0 && FileManager.default.fileExists(atPath: resumeCheckpointPath) {
                        resumeMonitor?.resumeTraining = true
                        autoResumePending = false
                    }
                    let total = json["total"] as? Int ?? 1
                    progress = min(1, Double(current) / Double(max(1, total)))
                    trainLoss = json["train_loss"] as? Double
                    validationLoss = json["val_loss"] as? Double
                    validationAccuracy = json["accuracy"] as? Double
                    currentEpoch = current
                    targetEpoch = total
                    phaseProgress = 1
                    if let train = trainLoss, let val = validationLoss {
                        points.append(ClassifierEpoch(epoch: current, train: train, validation: val, accuracy: validationAccuracy))
                    }
                    totalETA = Date().timeIntervalSince(trainingStarted) / Double(max(1,current)) * Double(max(0,total-current))
                    status = "\(simpleRun ? "Simple vision" : "MLP") epoch \(current)/\(total)"
                    lines.append(String(format: "Epoch %d/%d — train %.4f, validation %.4f, accuracy %.1f%%",
                        current, total, trainLoss ?? 0, validationLoss ?? 0,
                        (validationAccuracy ?? 0) * 100))
                case "vocabulary":
                    vocabularyKeys = json["keys"] as? [Int] ?? []
                    excludedKeys = json["excluded"] as? [Int] ?? []
                case "distribution":
                    distributionKeys = json["keys"] as? [Int] ?? []
                    distributions = json["series"] as? [String: [Double]] ?? [:]
                case "prediction_preview":
                    predictionPreview = json["path"] as? String
                case "preview":
                    if let path = json["path"] as? String, !previews.contains(path) { previews.append(path) }
                case "prepared":
                    preprocessTotal = json["frames"] as? Int ?? preprocessTotal
                    preprocessCompleted = preprocessTotal
                    phaseProgress = 1
                    lines.append("Prepared \(json["frames"] ?? 0) frames, \(json["features"] ?? 0) inputs.")
                case "info", "done", "error":
                    let detail = json["message"] as? String ?? message
                    lines.append(detail)
                    if simpleRun && running && json["kind"] as? String == "info" {
                        status = detail
                    }
                default: lines.append(message)
                }
            } else {
                lines.append(message)
            }
            if lines.count > 80 { lines.removeFirst(lines.count - 80) }
        }
    }

    #if canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
    private var nativeTask: Task<Void, Never>?

    /// Train the explicitly selected native baseline; no implicit torchvision
    /// checkpoint compatibility or silent substitution of pretrained models.
    func startNativeVision(dataset: String, output: String, monitor: TrainingController) {
        guard !running else { return }
        guard !dataset.isEmpty && !output.isEmpty,
              simpleEpochs > 0, simpleBatch > 0, simpleLR > 0,
              simpleLR.isFinite, simpleBatch <= 4096,
              (0...1).contains(flipProbability) else {
            status = "Invalid native Vision Simple configuration."
            return
        }
        let resume = monitor.resumeTraining
        let initialCheckpoint: URL?
        if !resume && monitor.initializationMode == "full" {
            let path = monitor.initializationCheckpoint.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !path.isEmpty, URL(fileURLWithPath: path).pathExtension.lowercased() == "safetensors",
                  FileManager.default.isReadableFile(atPath: path) else {
                status = "Choose a readable native MLX .safetensors checkpoint."
                return
            }
            initialCheckpoint = URL(fileURLWithPath: path)
        } else {
            initialCheckpoint = nil
        }
        // Native MLX always optimizes all trainable layers; Python initialization preferences do not apply.
        let augmentation = monitor.colorAugmentation ? NativeVisionAugmentation(
            brightness: monitor.brightnessAugmentation, contrast: monitor.contrastAugmentation,
            saturation: monitor.saturationAugmentation, sharpness: monitor.sharpnessAugmentation,
            hue: monitor.hueAugmentation) : NativeVisionAugmentation()
        guard ["native-baseline-v1", "mobilenet", "mobilenet_large", "resnet18", "resnet34", "resnet50", "resnet101", "efficientnet", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4"].contains(simpleBackbone) else {
            status = "MLX currently supports Native CNN baseline, MobileNetV3 Small/Large, ResNet-18/34/50/101 and EfficientNet B0/B2/B3/B4."
            return
        }
        let workers = max(1, monitor.prefetchWorkers)
        let prefetchSteps = max(0, monitor.prefetchSteps)
        let backbone = simpleBackbone
        let epochCount = simpleEpochs, batchSize = simpleBatch
        let rate = Float(simpleLR), exclusive = !simpleSimultaneous
        let idle = simpleIncludeNone, selected = selectedSimpleKeys
        let balancing = simpleBalance ? simpleBalanceTop : nil
        let maxControlSamples = UserDefaults.standard.integer(forKey: "GameAINet.simple.maxControlSamples")
        let flip = monitor.colorAugmentation ? flipProbability : 0
        let flipLeftCode = Int(flipLeft.trimmingCharacters(in: .whitespaces))
        let flipRightCode = Int(flipRight.trimmingCharacters(in: .whitespaces))
        guard flip == 0 || (flipLeftCode != nil && flipRightCode != nil && flipLeftCode != flipRightCode) else {
            status = "Horizontal flipping requires two distinct directional keys."
            return
        }
        let cacheGiB = monitor.totalCacheGiB.isFinite
            ? max(0, min(monitor.totalCacheGiB, TrainingController.maximumCacheGiB)) : 0
        let cacheBudget = Int(min(cacheGiB * 1024 * 1024 * 1024, Double(Int.max / 2)))
        let root = URL(fileURLWithPath: dataset, isDirectory: true)
        let checkpointDirectory = URL(fileURLWithPath: output, isDirectory: true)
            .appendingPathComponent("simple-mlx", isDirectory: true)
        let latest = checkpointDirectory.appendingPathComponent("latest.safetensors")
        let bestURL = checkpointDirectory.appendingPathComponent("best.safetensors")
        let startingEpoch: Int
        let previousBest: Double
        if resume {
            do {
                let metadata = try NativeVisionBaselineTrainer.checkpointMetadata(at: latest)
                guard metadata["optimizerIncluded"] == "true",
                      let raw = metadata["epoch"], let epoch = Int(raw),
                      epoch > 0, epoch <= Int.max - epochCount else {
                    status = "Latest MLX checkpoint does not support training resume."
                    return
                }
                startingEpoch = epoch
                let bestMetadata = try NativeVisionBaselineTrainer.checkpointMetadata(at: bestURL)
                guard let rawBest = bestMetadata["validationLoss"], let loss = Double(rawBest), loss.isFinite else {
                    status = "Invalid best MLX checkpoint validation loss."
                    return
                }
                previousBest = loss
            } catch {
                status = "Cannot resume MLX training: \(error.localizedDescription)"
                return
            }
        } else {
            startingEpoch = 0
            previousBest = .infinity
        }
        let finalEpoch = startingEpoch + epochCount
        running = true
        simpleRun = true
        let metricsURL = checkpointDirectory.appendingPathComponent("metrics.json")
        let historical: [ClassifierEpoch]
        if resume, let data = try? Data(contentsOf: metricsURL),
           let decoded = try? JSONDecoder().decode([ClassifierEpoch].self, from: data) {
            historical = decoded.filter { $0.epoch > 0 && $0.epoch <= startingEpoch }
                .sorted { $0.epoch < $1.epoch }
        } else {
            historical = []
        }
        points = historical
        resumeMonitor = monitor
        distributionKeys = []
        distributions = [:]
        vocabularyKeys = []
        excludedKeys = []
        currentEpoch = startingEpoch
        targetEpoch = finalEpoch
        progress = 0
        phase = "train"
        phaseProgress = 0
        trainLoss = nil
        validationLoss = nil
        validationAccuracy = nil
        epochETA = nil
        totalETA = nil
        trainingStarted = Date()
        epochStarted = Date()
        lines = []
        status = "Loading native Vision Simple recordings…"
        let signal: NativeEpochSignal? = {
            
            let fallback = URL(fileURLWithPath: output).lastPathComponent.lowercased().replacingOccurrences(of: "[^a-z0-9]+", with: "-", options: .regularExpression).trimmingCharacters(in: CharacterSet(charactersIn: "-"))
            do {
                let identity = try NativeEpochSignal.runIdentity(directory: checkpointDirectory, resume: resume,
                    project: monitor.epochSignalProject,
                    version: monitor.epochSignalVersion.isEmpty ? (fallback.isEmpty ? "training" : fallback) : monitor.epochSignalVersion)
                return NativeEpochSignal(url: monitor.epochSignalURL, project: identity.project,
                    version: identity.version, token: monitor.epochSignalToken, target: finalEpoch)
            } catch {
                NSLog("EpochSignal identity could not be persisted or restored: %@", error.localizedDescription)
                return nil
            }
        }()
        signal?.update(epoch: startingEpoch, history: historical)
        nativeTask = Task { [weak self] in
            let worker = Task.detached(priority: .userInitiated) { () throws -> [Int] in
                let dataset = try NativeVisionDataset(root: root, selectedKeys: selected,
                    exclusive: exclusive, forceKey: exclusive && !idle)
                let model = NativeVisionBaselineTrainer(output: dataset.keys.count + (exclusive && idle ? 1 : 0),
                    learningRate: rate, exclusive: exclusive, backbone: backbone)
                let cache = NativeVisionImageCache(budgetBytes: cacheBudget)
                if resume {
                    let restoredEpoch = try model.resumeCheckpoint(from: latest, keys: dataset.keys,
                        includeIdle: idle, imageSide: cache.side)
                    guard restoredEpoch == startingEpoch else {
                        throw NativeVisionBaselineTrainer.CheckpointError.incompatibleMetadata("epoch changed")
                    }
                } else if let initialCheckpoint {
                    try model.restoreCheckpoint(from: initialCheckpoint, keys: dataset.keys,
                        includeIdle: idle, imageSide: cache.side)
                }
                var history = historical
                var metricsError: Error?
                try model.run(dataset: dataset, cache: cache, epochs: epochCount,
                    batchSize: batchSize, balanceTopN: balancing, maxControlSamples: maxControlSamples, includeIdle: idle,
                    flipProbability: flip,
                    flipKeys: flipLeftCode.flatMap { left in flipRightCode.map { (left, $0) } },
                    checkpointDirectory: checkpointDirectory, workers: workers, prefetchSteps: prefetchSteps,
                    augmentation: augmentation, startingEpoch: startingEpoch, previousBest: previousBest,
                    cancelled: { Task.isCancelled || metricsError != nil },
                    onBatch: { batch in
                        let synchronizer = DispatchSemaphore(value: 0)
                        Task { @MainActor [weak self] in
                            defer { synchronizer.signal() }
                            guard let self, self.running else { return }
                            self.currentEpoch = batch.epoch
                            self.phase = batch.phase
                            self.phaseProgress = Double(batch.completed) / Double(max(1, batch.total))
                            let fraction = batch.phase == "train" ? self.phaseProgress * 0.8 : 0.8 + self.phaseProgress * 0.2
                            self.progress = (Double(batch.epoch - startingEpoch - 1) + fraction) / Double(epochCount)
                            self.epochETA = batch.epochETA
                            self.totalETA = batch.totalETA
                            if batch.phase == "train" { self.trainLoss = batch.loss }
                            else { self.validationLoss = batch.loss }
                            self.status = "MLX \(batch.phase) · epoch \(batch.epoch)/\(finalEpoch) · batch \(batch.completed)/\(batch.total)"
                        }
                        synchronizer.wait()
                    },
                    onEpoch: { result in
                        let point = ClassifierEpoch(epoch: result.number, train: result.trainingLoss,
                            validation: result.validationLoss, accuracy: result.accuracy)
                        history.removeAll { $0.epoch >= point.epoch }
                        history.append(point)
                        signal?.update(epoch: point.epoch, metrics: ["train_loss": point.train, "val_loss": point.validation, "val_accuracy": point.accuracy ?? .nan], reset: point.epoch == 1, history: history)
                        do {
                            try JSONEncoder().encode(history).write(to: metricsURL, options: .atomic)
                        } catch {
                            metricsError = error
                        }
                        let synchronizer = DispatchSemaphore(value: 0)
                        Task { @MainActor [weak self] in
                            defer { synchronizer.signal() }
                            guard let self, self.running else { return }
                            self.currentEpoch = result.number
                            self.progress = Double(result.number - startingEpoch) / Double(epochCount)
                            self.phaseProgress = 1
                            self.trainLoss = result.trainingLoss
                            self.validationLoss = result.validationLoss
                            self.validationAccuracy = result.accuracy
                            self.points.append(point)
                            self.resumeMonitor?.resumeTraining = true
                            self.distributionKeys = dataset.keys
                            self.vocabularyKeys = dataset.keys
                            self.distributions = [
                                "Validation recorded": result.recordedCounts.map(Double.init),
                                "Validation predicted": result.predictedCounts.map(Double.init)]
                            self.status = "MLX Vision Simple epoch \(result.number)/\(finalEpoch)"
                        }
                        synchronizer.wait()
                    })
                if let metricsError { throw metricsError }
                return dataset.keys
            }
            do {
                let vocabulary = try await withTaskCancellationHandler(
                    operation: { try await worker.value }, onCancel: { worker.cancel() })
                self?.vocabularyKeys = vocabulary
                self?.status = Task.isCancelled || worker.isCancelled ? "Stopped" : "MLX Vision Simple completed"
            } catch {
                self?.status = Task.isCancelled || worker.isCancelled ? "Stopped" : "MLX Vision Simple failed: \(error.localizedDescription)"
            }
            signal?.finish(epoch: self?.points.last?.epoch ?? startingEpoch,
                status: Task.isCancelled ? "stopped" : (self?.status.lowercased().contains("failed") == true ? "failed" : "finished"))
            self?.running = false
            self?.nativeTask = nil
        }
    }

    /// Entry point for an already exported feature cache. The existing Python
    /// start path remains unchanged until preparation and backend routing are wired.
    func startNativeMLP(cache: URL, output: URL, removeCacheAfterRun: Bool = false, resume: Bool = false) {
        guard !running else { return }
        let widths = hidden.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard !widths.isEmpty, widths.count <= 6, widths.allSatisfy({ (1...2048).contains($0) }),
              widths.count == hidden.split(separator: ",").count,
              (0..<1).contains(dropout), learningRate > 0, epochs > 0, batch > 0 else {
            status = "Invalid native MLP configuration"
            return
        }
        let epochCount = epochs, batchSize = batch, rate = Float(learningRate), drop = Float(dropout)
        let exclusive = !mlpSimultaneous, idle = simpleIncludeNone
        let flip = flipProbability
        let roles = parseCodes(keys) ?? []
        let left = roles.count >= 4 ? roles[2] : nil
        let right = roles.count >= 4 ? roles[3] : nil
        guard !exclusive || flip == 0 else {
            status = "Exclusive-action horizontal augmentation is not implemented yet"
            return
        }
        let directory = output.appendingPathComponent("mlp-mlx", isDirectory: true)
        let latest = directory.appendingPathComponent("latest.safetensors")
        let metricsURL = directory.appendingPathComponent("metrics.json")
        let startingEpoch: Int
        let previousBest: Float
        if resume {
            do {
                let metadata = try NativeVisionBaselineTrainer.checkpointMetadata(at: latest)
                let best = try NativeVisionBaselineTrainer.checkpointMetadata(at: directory.appendingPathComponent("best.safetensors"))
                guard let raw = metadata["epoch"], let epoch = Int(raw), epoch > 0, epoch <= Int.max - epochCount,
                      let rawLoss = best["validationLoss"], let loss = Float(rawLoss), loss.isFinite else {
                    throw NativeVisionBaselineTrainer.CheckpointError.incompatibleMetadata("epoch or best loss")
                }
                startingEpoch = epoch
                previousBest = loss
            } catch {
                status = "Cannot resume MLX MLP: \(error.localizedDescription)"
                if removeCacheAfterRun { try? FileManager.default.removeItem(at: cache) }
                return
            }
        } else {
            startingEpoch = 0
            previousBest = .infinity
        }
        let historical: [ClassifierEpoch]
        if resume, let data = try? Data(contentsOf: metricsURL),
           let decoded = try? JSONDecoder().decode([ClassifierEpoch].self, from: data) {
            historical = decoded.filter { $0.epoch > 0 && $0.epoch <= startingEpoch }.sorted { $0.epoch < $1.epoch }
        } else { historical = [] }
        let finalEpoch = startingEpoch + epochCount
        running = true
        simpleRun = false
        points = historical
        distributions = [:]
        distributionKeys = []
        currentEpoch = startingEpoch
        targetEpoch = finalEpoch
        progress = 0
        phase = "train"
        phaseProgress = 0
        trainLoss = nil
        validationLoss = nil
        validationAccuracy = nil
        status = "Loading MLX dataset…"
        trainingStarted = Date()
        let signal: NativeEpochSignal? = {
            guard let monitor = resumeMonitor else { return nil }
            let fallback = output.lastPathComponent.lowercased().replacingOccurrences(of: "[^a-z0-9]+", with: "-", options: .regularExpression).trimmingCharacters(in: CharacterSet(charactersIn: "-"))
            do {
                let identity = try NativeEpochSignal.runIdentity(directory: directory, resume: resume,
                    project: monitor.epochSignalProject,
                    version: monitor.epochSignalVersion.isEmpty ? (fallback.isEmpty ? "training" : fallback) : monitor.epochSignalVersion)
                return NativeEpochSignal(url: monitor.epochSignalURL, project: identity.project,
                    version: identity.version, token: monitor.epochSignalToken, target: finalEpoch)
            } catch {
                NSLog("EpochSignal identity could not be persisted or restored: %@", error.localizedDescription)
                return nil
            }
        }()
        signal?.update(epoch: startingEpoch, history: historical)
        nativeTask = Task { [weak self] in
            defer { if removeCacheAfterRun { try? FileManager.default.removeItem(at: cache) } }
            let worker = Task.detached(priority: .userInitiated) {
                let dataset = try NativeMLPDataset(directory: cache)
                let trainer = NativeMLPTrainer(input: dataset.manifest.features, hidden: widths,
                    output: dataset.manifest.keys.count + (exclusive && idle ? 1 : 0),
                    dropout: drop, learningRate: rate, objective: exclusive ? .exclusive : .multilabel)
                if resume {
                    let restored = try trainer.resumeCheckpoint(from: latest, dataset: dataset, includeIdle: exclusive && idle)
                    guard restored == startingEpoch else {
                        throw NativeVisionBaselineTrainer.CheckpointError.incompatibleMetadata("epoch changed")
                    }
                }
                var history = historical
                var metricsError: Error?
                let report: (NativeMLPTrainer.EpochResult) -> Void = { result in
                    let point = ClassifierEpoch(epoch: result.epoch, train: Double(result.trainingLoss),
                        validation: Double(result.validationLoss), accuracy: nil)
                    history.removeAll { $0.epoch >= point.epoch }
                    history.append(point)
                    signal?.update(epoch: point.epoch, metrics: ["train_loss": point.train, "val_loss": point.validation], reset: point.epoch == 1, history: history)
                    do { try JSONEncoder().encode(history).write(to: metricsURL, options: .atomic) }
                    catch { metricsError = error }
                    let synchronizer = DispatchSemaphore(value: 0)
                    Task { @MainActor [weak self] in
                        defer { synchronizer.signal() }
                        guard let self, self.running else { return }
                        self.currentEpoch = result.epoch
                        self.progress = Double(result.epoch - startingEpoch) / Double(epochCount)
                        self.phaseProgress = 1
                        self.trainLoss = Double(result.trainingLoss)
                        self.validationLoss = Double(result.validationLoss)
                        self.points.append(point)
                        self.resumeMonitor?.resumeTraining = true
                        self.distributionKeys = dataset.manifest.keys
                        self.distributions = ["Validation recorded": result.recordedCounts.map(Double.init),
                                              "Validation predicted": result.predictedCounts.map(Double.init)]
                        self.status = "MLX MLP epoch \(result.epoch)/\(finalEpoch)"
                    }
                    synchronizer.wait()
                }
                if exclusive {
                    try trainer.runExclusive(dataset: dataset, epochs: epochCount, batchSize: batchSize,
                        includeIdle: idle, checkpointDirectory: directory,
                        startingEpoch: startingEpoch, previousBest: previousBest,
                        cancelled: { Task.isCancelled || metricsError != nil }, onEpoch: report)
                } else {
                    try trainer.runMultilabel(dataset: dataset, epochs: epochCount, batchSize: batchSize,
                        flipProbability: flip, flipLeft: left, flipRight: right, checkpointDirectory: directory,
                        startingEpoch: startingEpoch, previousBest: previousBest,
                        cancelled: { Task.isCancelled || metricsError != nil }, onEpoch: report)
                }
                if let metricsError { throw metricsError }
            }
            do {
                try await withTaskCancellationHandler(operation: { try await worker.value },
                    onCancel: { worker.cancel() })
                self?.status = Task.isCancelled ? "Stopped" : "Completed"
            } catch {
                self?.status = "MLX training failed: \(error.localizedDescription)"
            }
            signal?.finish(epoch: self?.points.last?.epoch ?? startingEpoch,
                status: Task.isCancelled ? "stopped" : (self?.status.lowercased().contains("failed") == true ? "failed" : "finished"))
            self?.running = false
            self?.nativeTask = nil
        }
    }
    #endif

    func stop() {
        #if canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
        if let nativeTask { status = "Stopping…"; nativeTask.cancel(); return }
        #endif
        if process?.isRunning == true { status = "Stopping…"; process?.interrupt() }
    }
    func stopForWindowClose() {
        #if canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
        nativeTask?.cancel()
        #endif
        if process?.isRunning == true { process?.terminate() }
    }
}

#endif // Native Python-backed controller exists on macOS only.

// Shared YOLO/MLP and Simple Vision configuration on all Apple platforms.
struct MLPTrainingView: View {
    var openEpochSignal: () -> Void = {}
#if os(macOS)
    @ObservedObject var controller: MLPTrainingController
    @ObservedObject var trainer: TrainingController
#else
    @ObservedObject var controller: MobileClassifierSettings
    @ObservedObject var trainer: MobileTrainingSettings
#endif
    var session: ProjectSessionBindings = .local
    var simple = false
    @AppStorage("GameAINet.training.backend") private var trainingBackend = "pytorch"
    private var localNativeBackend: Bool {
#if os(macOS) && canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
        !session.isRemote && trainingBackend == "mlx"
#else
        false
#endif
    }
    var mobileDataset = ""
    var mobileOutput = ""
    private var datasetPath: String {
#if os(macOS)
        return session.string("training.dataset", fallback: trainer.dataset)
#else
        return session.string("training.dataset", fallback: mobileDataset)
#endif
    }
    private var outputPath: String {
#if os(macOS)
        return session.string("training.output", fallback: trainer.output)
#else
        return session.string("training.output", fallback: mobileOutput)
#endif
    }
    private var isRunning: Bool {
#if os(macOS)
        return session.bool("training.classifier.running", fallback: controller.running)
#else
        return session.bool("training.classifier.running", fallback: false)
#endif
    }
    private var status: String {
#if os(macOS)
        return session.string("training.classifier.status", fallback: controller.status)
#else
        return session.string("training.classifier.status", fallback: "")
#endif
    }
    private var remoteHostBusy: Bool { session.isRemote && session.bool("host.busy", fallback: true) }
    private var availableBackend: Bool {
#if os(macOS)
        return !session.isMobileHost
#else
        return session.isRemote && session.hostPlatform == .mac
#endif
    }
    private var cachedMaximumGiB: Double {
#if os(macOS)
        return session.doubleValue("host.maximumCacheGiB", fallback: TrainingController.maximumCacheGiB)
#else
        return session.doubleValue("host.maximumCacheGiB", fallback: 0)
#endif
    }
    private var localProgress: Double {
#if os(macOS)
        return controller.progress
#else
        return 0
#endif
    }
    private var localValidationLoss: Double? {
#if os(macOS)
        return controller.validationLoss
#else
        return nil
#endif
    }
    private var localTrainLoss: Double? {
#if os(macOS)
        return controller.trainLoss
#else
        return nil
#endif
    }
    private var localValidationAccuracy: Double? {
#if os(macOS)
        return controller.validationAccuracy
#else
        return nil
#endif
    }
    private var displayLogs: [String] {
#if os(macOS)
        if !session.isRemote { return controller.lines }
#endif
        guard case .array(let array)? = session.value("training.classifier.logs") else { return [] }
        return array.compactMap { if case .text(let str) = $0 { return str }; return nil }
    }
    private func startClassifier() {
#if os(macOS)
        session.action("training.start") {
            controller.start(command: "train", dataset: trainer.dataset, output: trainer.output, python: trainer.python, simple: simple, monitor: trainer)
        }
#else
        session.action("training.start") {}
#endif
    }
    private func preprocessClassifier(force: Bool = false) {
#if os(macOS)
        session.action("training.prepare", arguments: ["force": .bool(force)]) {
            controller.start(command: "prepare", dataset: trainer.dataset, output: trainer.output,
                python: trainer.python, simple: simple, monitor: trainer, forcePreprocess: force)
        }
#else
        session.action("training.prepare", arguments: ["force": .bool(force)]) {}
#endif
    }
    private func stopClassifier() {
#if os(macOS)
        session.action("training.stop") { controller.stop() }
#else
        session.action("training.stop") {}
#endif
    }
    @State private var keyboardCount = 0
    @State private var selectedPreview: String? = nil

    var body: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                WorkspaceHeading(title: simple ? "Simple Vision" : "YOLO + MLP", subtitle: "Configure and train gameplay models", icon: "brain.head.profile", status: session.isRemote ? status : (datasetPath.isEmpty || outputPath.isEmpty ? "Select dataset and checkpoints" : status), running: isRunning)
                GlassEffectContainer(spacing: 12) {
                    WorkspaceMosaic(viewport: viewport.size) {
                        WorkspaceSharedControls()
#if os(macOS)
                        if !session.isRemote {
                            WorkspacePanel(title: "Training backend", icon: "cpu", compact: true) {
                                Picker("Backend", selection: $trainingBackend) {
                                    Text("PyTorch (Python)").tag("pytorch")
#if canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
                                    Text("MLX (Native)").tag("mlx")
#endif
                                }
                                .pickerStyle(.segmented)
                                Text(localNativeBackend ? "Native MLX training" : "Python / PyTorch training")
                                    .font(.caption).foregroundStyle(.secondary)
                            }.workspaceCell(.small).disabled(isRunning)
                        }
#endif
#if os(macOS)
                        TrainingSpeedometerPanel(dataset: session.isRemote ? "" : trainer.dataset).workspaceCell(.tiny)
#endif
            WorkspaceAction(title: "Start training", icon: "play.fill") { startClassifier() }
                .disabled(!availableBackend || remoteHostBusy || (!session.isRemote && (datasetPath.isEmpty || outputPath.isEmpty)) || isRunning).workspaceCell(.tiny)
#if os(macOS)
            WorkspaceAction(title: "EpochSignal", icon: "antenna.radiowaves.left.and.right", action: openEpochSignal).disabled(session.isRemote).workspaceCell(.tiny)
#endif
#if os(macOS)
            if !trainer.resumeTraining {
                Group {
                    if trainer.initializationMode == "full" {
                        WorkspacePanel(title: "Initial weights", icon: "slider.horizontal.3", infoTopic: "checkpoint", compact: true) {
                            Toggle("Initialize from compatible checkpoint", isOn: Binding(
                                get: { trainer.initializationMode == "full" },
                                set: { trainer.initializationMode = $0 ? "full" : "imagenet" }))
                            TextField("Checkpoint path", text: $trainer.initializationCheckpoint)
                                .textFieldStyle(.roundedBorder)
                            Button("Choose checkpoint…") {
                                let panel = NSOpenPanel()
                                panel.canChooseFiles = true
                                panel.canChooseDirectories = false
                                if panel.runModal() == .OK, let url = panel.url {
                                    trainer.initializationCheckpoint = url.path
                                }
                            }
                        }
                    } else {
                        WorkspaceAction(title: "Initial weights", icon: "slider.horizontal.3") {
                            trainer.initializationMode = "full"
                        }.help("Initialize from a compatible checkpoint")
                    }
                }.workspaceCell(trainer.initializationMode == "full" ? .small : .tiny).disabled(session.isRemote)
            }
#endif
            WorkspacePanel(title: "Dataset and output", icon: "folder", compact: true) {
                if session.isRemote {
                    LabeledContent("Dataset", value: session.string("training.dataset", fallback: ""))
                    LabeledContent("Checkpoints", value: session.string("training.output", fallback: ""))
                } else {
#if os(macOS)
                    TrainingDirectoryRow(title: "Dataset", path: $trainer.dataset)
                    TrainingDirectoryRow(title: "Checkpoints", path: $trainer.output)
#else
                    LabeledContent("Dataset", value: datasetPath)
                    LabeledContent("Checkpoints", value: outputPath)
#endif
                }
            }.workspaceCell(.small)
            if !simple {
            WorkspacePanel(title: "Training duration", icon: "clock", infoTopic: "epochs") {
                WorkspaceLabeledPicker(session.bool("training.resume", fallback: trainer.resumeTraining) ? "Additional epochs" : "Epochs", selection: session.integer($controller.epochs, field: "training.mlp.epochs")) {
                    ForEach([5, 10, 20, 50, 100, 150, 200, 250, 300, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000], id: \.self) { n in
                        Text(n.formatted()).tag(n)
                    }
                }
                .pickerStyle(.menu)
            }.workspaceCell(.small).disabled(isRunning)
            }
            if simple {
                SharedSimpleClassifierPanel(simpleBackbone: session.text($controller.simpleBackbone, field: "training.simple.backbone"), simplePretrained: session.toggle($controller.simplePretrained, field: "training.simple.simplePretrained"), simpleFreeze: session.toggle($controller.simpleFreeze, field: "training.simple.simpleFreeze"), simpleBatch: session.integer($controller.simpleBatch, field: "training.simple.batch"), simpleLR: session.number($controller.simpleLR, field: "training.simple.learningRate"), epochs: session.integer($controller.simpleEpochs, field: "training.simple.epochs"), resumeTraining: session.bool("training.resume", fallback: trainer.resumeTraining), running: isRunning,
                    offerNativeBaseline: localNativeBackend)
                SharedSimpleBalancePanel(simpleBalance: session.toggle($controller.simpleBalance, field: "training.simple.balance"), simpleBalanceTop: session.integer($controller.simpleBalanceTop, field: "training.simple.simpleBalanceTop"), running: isRunning)
                WorkspacePanel(title: "", icon: "keyboard") {
                    if session.isRemote {
                        SharedRemoteKeySelectionPanel(session: session, field: "training.simple.keys", choicesField: "training.keyboardVocabulary", selection: session.keySelection($controller.selectedSimpleKeys, field: "training.simple.keys"))
                    } else {
#if os(macOS)
                        KeyboardSelectionView(directory: trainer.dataset, selection: session.keySelection($controller.selectedSimpleKeys, field: "training.simple.keys"), selectionDataset: $controller.simpleSelectionDataset, onCount: { keyboardCount = $0 })
#else
                        Text("Keyboard vocabulary is configured on the training host.").font(.caption).foregroundStyle(.secondary)
#endif
                    }
                }.workspaceCell(.keyboard(count: session.isRemote ? session.objects("training.keyboardVocabulary").count : keyboardCount)).disabled(isRunning)
            } else {
            SharedDetectorPanel(detector: session.text($controller.detector, field: "training.mlp.detector"), customWeights: session.text($controller.customWeights, field: "training.mlp.customWeights"), confidence: session.number($controller.confidence, field: "training.mlp.confidence"), detectionWorkers: session.integer($controller.detectionWorkers, field: "training.mlp.detectionWorkers"), detectionBatch: session.integer($controller.detectionBatch, field: "training.mlp.detectionBatch"), running: isRunning)
            SharedDenseMLPPanel(hidden: session.text($controller.hidden, field: "training.mlp.hidden"), dropout: session.number($controller.dropout, field: "training.mlp.dropout"), batch: session.integer($controller.batch, field: "training.mlp.batch"), learningRate: session.number($controller.learningRate, field: "training.mlp.learningRate"), running: isRunning)
            WorkspacePanel(title: "Select driving keys (MLP outputs)", icon: "slider.horizontal.3", infoTopic: "driving-keys", settingsColumns: true) {
                HStack {
                    Button("Arrow keys") { session.set("training.mlp.keys", .text("126,125,123,124,49")) { controller.keys = "126,125,123,124,49" } }
                    Button("WASD") { session.set("training.mlp.keys", .text("13,1,0,2,49")) { controller.keys = "13,1,0,2,49" } }
                    Button("IJKL") { session.set("training.mlp.keys", .text("34,40,38,37,49")) { controller.keys = "34,40,38,37,49" } }
                }
                .buttonStyle(.glass)
                .disabled(isRunning)
                TextField("Accelerate, brake, left, right, handbrake (macOS keycodes)", text: session.text($controller.keys, field: "training.mlp.keys"))
                    .textFieldStyle(.roundedBorder)
                    .disabled(isRunning)
            }.workspaceCell(.medium)
            }
            if simple {
                SharedCachePrefetchPanel(total: session.number($trainer.totalCacheGiB, field: "training.totalCacheGiB"), validation: session.number($trainer.validationCacheGiB, field: "training.validationCacheGiB"), workers: session.integer($trainer.prefetchWorkers, field: "training.prefetchWorkers"), steps: session.integer($trainer.prefetchSteps, field: "training.prefetchSteps"), maximum: cachedMaximumGiB).disabled(isRunning)
                SharedTrainingAugmentationPanel(colorAugmentation: session.toggle($trainer.colorAugmentation, field: "training.colorAugmentation"), brightnessAugmentation: session.number($trainer.brightnessAugmentation, field: "training.brightnessAugmentation"), contrastAugmentation: session.number($trainer.contrastAugmentation, field: "training.contrastAugmentation"), saturationAugmentation: session.number($trainer.saturationAugmentation, field: "training.saturationAugmentation"), sharpnessAugmentation: session.number($trainer.sharpnessAugmentation, field: "training.sharpnessAugmentation"), hueAugmentation: session.number($trainer.hueAugmentation, field: "training.hueAugmentation"), dataset: session.isRemote ? "" : datasetPath, flipProbability: session.number($controller.flipProbability, field: "training.flipProbability"), flipLeft: session.text($controller.flipLeft, field: "training.flipLeft"), flipRight: session.text($controller.flipRight, field: "training.flipRight")).disabled(isRunning)
#if os(macOS)
                if !session.isRemote && !trainer.dataset.isEmpty {
                    WorkspacePanel(title: "", icon: "chart.xyaxis.line") {
                        InputFrequencyChart(directory: URL(fileURLWithPath: trainer.dataset), selectedKeys: controller.selectedSimpleKeys, compact: true, showsControlCap: true)
                    }.workspaceCell(.medium)
                }
#endif
                if session.isRemote, case .object(let values)? = session.value("training.classifier.distributions") {
                    let keys = session.integers("training.classifier.distributionKeys", fallback: [])
                    let groups = values.compactMapValues { element -> [Double]? in
                        guard case .array(let array) = element else { return nil }
                        return array.compactMap { if case .number(let v) = $0 { return v }; return nil }
                    }
                    WorkspacePanel(title: "Input event frequencies", icon: "chart.xyaxis.line", kind: .chart) {
                        SharedDashboardDistribution(keys: keys, series: groups)
                    }.workspaceCell(.medium)
                }
            }
            if !simple {
                Group {
                    if session.bool("training.colorAugmentation", fallback: trainer.colorAugmentation) {
                        WorkspacePanel(title: "Image augmentation", icon: "photo.badge.plus", infoTopic: "augmentation") {
                            Toggle("Enable image augmentation", isOn: session.toggle($trainer.colorAugmentation, field: "training.colorAugmentation"))
                            Slider(value: session.number($controller.flipProbability, field: "training.flipProbability"), in: 0...1, step: 0.05) {
                                Text("Horizontal flip: \(session.doubleValue("training.flipProbability", fallback: controller.flipProbability), format: .percent)")
                            }
                            Text("Uses left and right from driving keys.").font(.caption)
                        }
                    } else {
                        WorkspaceAction(title: "Image augmentation", icon: "photo.badge.plus") {
                            session.set("training.colorAugmentation", .bool(true)) { trainer.colorAugmentation = true }
                        }
                    }
                }.workspaceCell(session.bool("training.colorAugmentation", fallback: trainer.colorAugmentation) ? .small : .tiny).disabled(isRunning)
            }
            if isRunning {
                WorkspacePanel(title: "Progress", icon: "clock", compact: true) {
                    ProgressView(value: max(0, min(1, session.doubleValue("training.classifier.overallProgress", fallback: localProgress))))
                    Text(status).font(.caption).lineLimit(1)
                }.workspaceCell(.wide)
            }
            if isRunning {
            WorkspacePanel(title: "Preprocessing and training", icon: "slider.horizontal.3", settingsColumns: true) {
                HStack {
                    Button("Preprocess dataset") {
                        preprocessClassifier()
                    }
                    if !simple {
                        Button("Rebuild preprocessing") {
                            preprocessClassifier(force: true)
                        }
                    }

                }
                .disabled(!availableBackend || (!session.isRemote && (datasetPath.isEmpty || outputPath.isEmpty)) || isRunning)
                if isRunning {
                    Button("Stop preprocessing/training") { stopClassifier() }
                }
                Text(status).font(.caption)
                if let loss = session.optionalNumber("training.classifier.validationLoss", local: localValidationLoss),
                   let train = session.optionalNumber("training.classifier.trainLoss", local: localTrainLoss) {
                    LabeledContent("Training loss", value: String(format: "%.5f", train))
                    LabeledContent("Validation loss", value: String(format: "%.5f", loss))
                }
                if let accuracy = session.optionalNumber("training.classifier.validationAccuracy", local: localValidationAccuracy) {
                    LabeledContent("Validation key accuracy", value: String(format: "%.1f%%", accuracy * 100))
                }
                Text(simple ? "Uses existing PyTorch training dependencies." : "Run once: .venv/bin/python -m pip install -r training/mlp-requirements.txt. On Apple Silicon, PyTorch uses MPS when available.")
                    .font(.caption).foregroundStyle(.secondary)
            }.workspaceCell(.small)
            } else {
                WorkspaceAction(title: "Preprocess dataset", icon: "gearshape") {
                    preprocessClassifier()
                }.disabled(!availableBackend || remoteHostBusy || (!session.isRemote && (datasetPath.isEmpty || outputPath.isEmpty))).workspaceCell(.tiny)
                if !simple {
                    WorkspaceAction(title: "Rebuild preprocessing", icon: "arrow.clockwise") {
                        preprocessClassifier(force: true)
                    }.disabled(!availableBackend || (!session.isRemote && (datasetPath.isEmpty || outputPath.isEmpty))).workspaceCell(.tiny)
                }
            }
#if os(macOS)
            if !simple && !session.isRemote && !controller.previews.isEmpty {
                WorkspacePanel(title: "YOLO detection examples", icon: "photo") {
                    Text("Green: retained bounding boxes. Cyan: sampled road boundaries. Select an image to enlarge.")
                        .font(.caption).foregroundStyle(.secondary)
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 180))], spacing: 8) {
                        ForEach(controller.previews, id: \.self) { path in
                            if let image = NSImage(contentsOfFile: path) {
                                Button { selectedPreview = path } label: {
                                    Image(nsImage: image).resizable().scaledToFit()
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                    Button("Show exported previews in Finder") {
                        if let first = controller.previews.first {
                            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: first)])
                        }
                    }
                }.workspaceCell(.large)
            }
#endif
            if !displayLogs.isEmpty {
                WorkspacePanel(title: "Process output", icon: "slider.horizontal.3") {
                    Button("Copy all logs") {
#if os(macOS)
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(displayLogs.joined(separator: "\n"), forType: .string)
#else
                        UIPasteboard.general.string = displayLogs.joined(separator: "\n")
#endif
                    }
                    Text(displayLogs.joined(separator: "\n"))
                        .font(.system(.caption, design: .monospaced))
                        .textSelection(.enabled)
                }.workspaceCell(.large)
            }
        }
        }
        }
        }

#if os(macOS)
        .sheet(isPresented: Binding(get: { selectedPreview != nil }, set: { if !$0 { selectedPreview = nil } })) {
            VStack {
                if let path = selectedPreview, let image = NSImage(contentsOfFile: path) {
                    Image(nsImage: image).resizable().scaledToFit()
                }
                Button("Close") { selectedPreview = nil }
            }
            .padding().frame(minWidth: 700, minHeight: 450)
        }
#endif
    }

#if os(macOS)
    private func chooseFolder(_ update: (URL) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { update(url) }
    }
#endif
}

#if os(macOS)
// Keep in-flight reads shared across workspace cell reconstruction.
private actor KeyboardCountsLoader {
    static let shared = KeyboardCountsLoader()
    private var pending: [String: Task<[Int: Int], Never>] = [:]

    func read(_ path: String) async -> [Int: Int] {
        if let task = pending[path] { return await task.value }
        let task = Task.detached(priority: .utility) {
            InputFrequencyReader.keyboardPressCounts(URL(fileURLWithPath: path))
        }
        pending[path] = task
        let result = await task.value
        pending[path] = nil
        return result
    }
}

struct KeyboardSelectionView: View {
    @Environment(\.workspaceCellSpan) private var cellSpan
    @Environment(\.workspaceAccent) private var accent
    let directory: String
    @Binding var selection: Set<Int>?
    @Binding var selectionDataset: String?
    var onCount: (Int) -> Void = { _ in }
    @State private var counts: [Int: Int] = [:]
    @State private var loading = true
    @State private var loadedDirectory: String?

    var body: some View {
        SharedKeyboardSelectionGrid(counts: counts, names: Dictionary(uniqueKeysWithValues: counts.keys.map { ($0, InputFrequencyReader.keyName($0)) }), loading: loading, selection: $selection)
        .task(id: directory) {
            guard loadedDirectory != directory else { return }
            loading = true
            if selectionDataset != directory {
                selection = nil
                selectionDataset = directory
            }
            guard !directory.isEmpty else { counts = [:]; loading = false; return }
            let path = directory
            counts = InputFrequencyReader.cached(URL(fileURLWithPath: path))?.keyPresses ?? [:]
            if !counts.isEmpty { onCount(counts.count) }
            let result = await KeyboardCountsLoader.shared.read(path)
            guard !Task.isCancelled else { return }
            counts = result
            loadedDirectory = path
            loading = false
            onCount(result.count)
        }
    }
}

#endif
import SwiftUI
struct SharedKeyboardSelectionGrid: View {
    @Environment(\.workspaceCellSpan) private var cellSpan
    @Environment(\.workspaceAccent) private var accent
    let counts: [Int: Int]
    let names: [Int: String]
    let loading: Bool
    @Binding var selection: Set<Int>?
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 4) {
                Label("Select keyboard inputs to include", systemImage: "keyboard")
                    .font(.headline).foregroundStyle(.secondary).lineLimit(1).minimumScaleFactor(0.5)
                EducationInfoButton(topic: "keyboard-classes")
                Spacer(minLength: 0)
                Button("Select all") { selection = Set(counts.keys) }
                Button("Deselect all") { selection = [] }
            }.controlSize(.small)
                .workspaceSearchable("Select keyboard inputs to include")
            if loading && counts.isEmpty { ProgressView("Reading recorded keys…") }
            else if counts.isEmpty { Text("No recorded keyboard keys found.").foregroundStyle(.secondary) }
            else {
                LazyVGrid(columns: cellSpan == .medium ? Array(repeating: GridItem(.flexible(minimum: 0), spacing: 5), count: 6) : [GridItem(.adaptive(minimum: 72), spacing: 5)], spacing: 5) {
                    ForEach(counts.keys.sorted(), id: \.self) { key in
                        let enabled = selection?.contains(key) ?? true
                        Button {
                            var next = selection ?? Set(counts.keys)
                            if enabled { next.remove(key) } else { next.insert(key) }
                            selection = next
                        } label: {
                            VStack(spacing: 2) {
                                HStack(spacing: 3) { Text(names[key] ?? "Key \(key)").font(.caption.bold()); Image(systemName: enabled ? "checkmark.circle.fill" : "circle").font(.caption2) }
                                Text("\((counts[key] ?? 0).formatted())").font(.caption2).monospacedDigit()
                            }
                            .foregroundStyle(enabled ? Color.white : Color.secondary)
                            .frame(maxWidth: .infinity, minHeight: 32)
                            .padding(4)
                            .background(enabled ? accent : Color.clear, in: RoundedRectangle(cornerRadius: 9))
                            .overlay(RoundedRectangle(cornerRadius: 9).strokeBorder(enabled ? accent : Color.secondary.opacity(0.3), lineWidth: 1))
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.vertical, 2)
                Text("\(selection?.intersection(Set(counts.keys)).count ?? counts.count) of \(counts.count) keys selected.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

struct SharedSimpleClassifierPanel: View {
    @Binding var simpleBackbone: String
    @Binding var simplePretrained: Bool
    @Binding var simpleFreeze: Bool
    @Binding var simpleBatch: Int
    @Binding var simpleLR: Double
    @Binding var epochs: Int
    let resumeTraining: Bool
    let running: Bool
    var offerNativeBaseline: Bool = false
    var body: some View {
WorkspacePanel(title: "Image classifier and optimization", icon: "slider.horizontal.3", infoTopic: "simple", settingsColumns: true) {
                    WorkspaceLabeledPicker("Encoder", selection: $simpleBackbone) {
                        ForEach(["mobilenet", "mobilenet_large"] + (offerNativeBaseline ? ["native-baseline-v1"] : []) + ["resnet18", "resnet34", "resnet50", "resnet101", "efficientnet", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4"], id: \.self) { name in
                            Text(name == "native-baseline-v1" ? "Native CNN baseline (MLX only)" : name).tag(name)
                        }
                    }
                    if offerNativeBaseline {
                        LabeledContent("Initialization", value: resumeTraining ? "Resume checkpoint" : "Random or compatible MLX checkpoint")
                        Text("All trainable layers are optimized. ImageNet pretrained weights are not available in MLX.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Toggle("Pretrained weights", isOn: $simplePretrained)
                        Toggle("Freeze encoder", isOn: $simpleFreeze)
                            .disabled(!simplePretrained)
                    }
                    WorkspaceLabeledPicker("Batch size", selection: $simpleBatch) {
                        ForEach([1,2,4,8,16,32,64,128,256,512,1024], id: \.self) { n in Text(String(n)).tag(n) }
                    }
                    WorkspaceLabeledPicker(resumeTraining ? "Additional epochs" : "Epochs", selection: $epochs) {
                        ForEach([5, 10, 20, 50, 100, 150, 200, 250, 300, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000], id: \.self) { n in
                            Text(n.formatted()).tag(n)
                        }
                    }
                    HStack {
                        EducationLabel(title: "Learning rate", topic: "learning-rate")
                        TextField("0.001", value: $simpleLR, format: .number)
                            .textFieldStyle(.roundedBorder)
                    }
                }.workspaceCell(.medium)
                .disabled(running)
    }
}

struct SharedSimpleBalancePanel: View {
    @Binding var simpleBalance: Bool
    @Binding var simpleBalanceTop: Int
    let running: Bool
    var body: some View {
WorkspacePanel(title: "Dataset balancing", icon: "slider.horizontal.3", infoTopic: "balancing", settingsColumns: true) {
                    Toggle("Balance training frames", isOn: $simpleBalance)
                    Stepper("Average of top \(simpleBalanceTop) keys", value: $simpleBalanceTop, in: 1...20)
                        .disabled(!simpleBalance)
                }.workspaceCell(.small).disabled(running)
    }
}

struct SharedDetectorPanel: View {
    @Binding var detector: String
    @Binding var customWeights: String
    @Binding var confidence: Double
    @Binding var detectionWorkers: Int
    @Binding var detectionBatch: Int
    let running: Bool
    var body: some View {
WorkspacePanel(title: "Detector and feature preprocessing", icon: "slider.horizontal.3", infoTopic: "detector", settingsColumns: true) {
                WorkspaceLabeledPicker("Detector", selection: $detector) {
                    Text("Driving: Fine-tuned YOLO26s-sem 256 + YOLO26n 512").tag("yolo26roadft")
                    Text("Driving: Original YOLO26s-sem 256 + YOLO26n 512").tag("yolo26road")
                    Text("Driving: YOLOPv2 (objects + road + lanes)").tag("yolopv2")
                    Text("Driving: YOLO11n + PIDNet-S (objects + road)").tag("pidnet")
                    Text("Driving: BDD100K YOLO11 Nano").tag("bdd11n")
                    Text("Driving: BDD100K YOLO11 Small").tag("bdd11s")
                    Text("Driving: CARLA YOLO11 Small").tag("carla11s")
                    Text("General: YOLO11 Nano (COCO)").tag("yolo11n")
                    Text("General: YOLO11 Small (COCO)").tag("yolo11s")
                    Text("General: YOLOv8 Nano (COCO)").tag("yolov8n")
                    Text("General: YOLOv8 Small (COCO)").tag("yolov8s")
                    Text("General: YOLO26 Nano (COCO)").tag("yolo26n")
                    Text("Custom pretrained Ultralytics weights…").tag("custom")
                }
                if detector == "custom" {
                    TextField("Absolute .pt weights file", text: $customWeights)
                        .textFieldStyle(.roundedBorder)
                }
                HStack {
                    Text("Minimum confidence: \(Int(confidence * 100))%")
                    Slider(value: $confidence, in: 0.05...0.9, step: 0.05)
                }
                Stepper("Image loading workers: \(detectionWorkers)", value: $detectionWorkers, in: 1...64)
                    .disabled(running)
                Stepper("Detection batch: \(detectionBatch)", value: $detectionBatch, in: 1...512)
                    .disabled(running)
            }.workspaceCell(.medium)
    }
}

struct SharedDenseMLPPanel: View {
    @Binding var hidden: String
    @Binding var dropout: Double
    @Binding var batch: Int
    @Binding var learningRate: Double
    let running: Bool
    var body: some View {
WorkspacePanel(title: "Dense MLP architecture and optimization", icon: "brain.head.profile", infoTopic: "mlp", settingsColumns: true) {
                TextField("Hidden units (comma-separated)", text: $hidden)
                    .textFieldStyle(.roundedBorder)
                WorkspaceLabeledPicker("Dropout", selection: $dropout) {
                    ForEach([0.0, 0.1, 0.2, 0.3, 0.5], id: \.self) { value in
                        Text("\(Int(value * 100))%").tag(value)
                    }
                }
                WorkspaceLabeledPicker("Batch size", selection: $batch) {
                    ForEach([16,32,64,128,256], id: \.self) { n in
                        Text(String(n)).tag(n)
                    }
                }
                HStack {
                    EducationLabel(title: "Learning rate", topic: "learning-rate")
                    TextField("0.001", value: $learningRate, format: .number)
                        .textFieldStyle(.roundedBorder)
                }
            }.workspaceCell(.large)
    }
}
