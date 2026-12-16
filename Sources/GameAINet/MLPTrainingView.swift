import SwiftUI
import AppKit

// Deliberately separate from TrainingController: never modifies the advanced model
// configuration, image checkpoints, or trainer's running process.
struct ClassifierEpoch: Identifiable {
    var id: Int { epoch }
    let epoch: Int
    let train: Double
    let validation: Double
    let accuracy: Double?
}

@MainActor
final class MLPTrainingController: ObservableObject {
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
    @Published private(set) var running = false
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
        guard !running else { return }
        guard !dataset.isEmpty && !output.isEmpty else {
            status = "Choose a recording dataset and an output directory."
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
        worker.arguments = ["-u", script.path, command,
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
            if simpleBalance { worker.arguments?.append(contentsOf: ["--balance", "--balance-top", String(simpleBalanceTop)]) }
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
        if command == "train" {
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
                    lines.append(json["message"] as? String ?? message)
                default: lines.append(message)
                }
            } else {
                lines.append(message)
            }
            if lines.count > 80 { lines.removeFirst(lines.count - 80) }
        }
    }

    func stop() { if process?.isRunning == true { status = "Stopping…"; process?.interrupt() } }
    func stopForWindowClose() { if process?.isRunning == true { process?.terminate() } }
}

struct MLPTrainingView: View {
    @ObservedObject var controller: MLPTrainingController
    @ObservedObject var trainer: TrainingController
    var simple = false
    @State private var selectedPreview: String? = nil

    var body: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                GlassEffectContainer(spacing: 12) {
                    WorkspaceMosaic(viewport: viewport.size) {
                        WorkspaceSharedControls()
            WorkspacePanel(title: "Overview", icon: "slider.horizontal.3") {
                Label(simple ? "Simple Vision" : "YOLO + MLP", systemImage: simple ? "eye" : "viewfinder").font(.title2.bold()).foregroundStyle(simple ? Color.purple : Color.teal)
                Text(simple ? "Single-frame image classifier · keyboard state" : "Frozen object detector · compact features · dense classifier").font(.callout).foregroundStyle(.secondary)
            }.workspaceCell(.medium)
            WorkspacePanel(title: "Start new training or resume", icon: "slider.horizontal.3") {
                    HStack { EducationInfoButton(topic: "checkpoint"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                TrainingRunModePicker(resume: $trainer.resumeTraining, output: trainer.output, folder: simple ? "simple" : "mlp")
                if !trainer.resumeTraining {
                    Toggle("Initialize from compatible checkpoint", isOn: Binding(
                        get: { trainer.initializationMode == "full" },
                        set: { trainer.initializationMode = $0 ? "full" : "imagenet" }))
                    if trainer.initializationMode == "full" {
                        TextField("Checkpoint path", text: $trainer.initializationCheckpoint)
                        Button("Choose checkpoint…") {
                            let panel = NSOpenPanel()
                            panel.canChooseFiles = true
                            panel.canChooseDirectories = false
                            if panel.runModal() == .OK, let url = panel.url {
                                trainer.initializationCheckpoint = url.path
                            }
                        }
                    }
                }
            }.workspaceCell(.medium)
            WorkspacePanel(title: "Dataset and output", icon: "slider.horizontal.3") {
                HStack {
                    Text(trainer.dataset.isEmpty ? "No dataset selected" : trainer.dataset)
                        .lineLimit(1).truncationMode(.middle)
                    Spacer()

                }
                HStack {
                    Text(trainer.output.isEmpty ? "No output selected" : trainer.output)
                        .lineLimit(1).truncationMode(.middle)
                    Spacer()

                }
                Text(simple ? "Simple checkpoints and labels are stored under output/simple/." : "The original frames and advanced best.pt/latest.pt are never modified. MLP files are stored under output/mlp/.")
                    .font(.caption).foregroundStyle(.secondary)
            }.workspaceCell(.small)
            WorkspacePanel(title: "Training duration", icon: "clock") {
                    HStack { EducationInfoButton(topic: "epochs"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                Picker(trainer.resumeTraining ? "Additional epochs" : "Epochs", selection: simple ? $controller.simpleEpochs : $controller.epochs) {
                    ForEach([5, 10, 20, 50, 100, 150, 200, 250, 300, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000], id: \.self) { n in
                        Text(n.formatted()).tag(n)
                    }
                }
                .pickerStyle(.menu)
            }.workspaceCell(.small).disabled(controller.running)
            if simple {
                WorkspacePanel(title: "Image classifier and optimization", icon: "slider.horizontal.3") {
                    HStack { EducationInfoButton(topic: "simple"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    Picker("Encoder", selection: $controller.simpleBackbone) {
                        ForEach(["mobilenet", "mobilenet_large", "resnet18", "resnet34", "resnet50", "resnet101", "efficientnet", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4"], id: \.self) { name in
                            Text(name).tag(name)
                        }
                    }
                    Toggle("Pretrained weights", isOn: $controller.simplePretrained)
                    Toggle("Freeze encoder", isOn: $controller.simpleFreeze)
                        .disabled(!controller.simplePretrained)
                    Picker("Batch size", selection: $controller.simpleBatch) {
                        ForEach([8,16,32,64,128], id: \.self) { n in Text(String(n)).tag(n) }
                    }
                    TextField("Learning rate", value: $controller.simpleLR, format: .number)
                    Text("Each screenshot predicts all held keyboard keys at the next screenshot. Vocabulary is extracted from training data.")
                        .font(.caption).foregroundStyle(.secondary)
                }.workspaceCell(.large)
                .disabled(controller.running)
                WorkspacePanel(title: "Dataset balancing", icon: "slider.horizontal.3") {
                    HStack { EducationInfoButton(topic: "balancing"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    Toggle("Balance training frames", isOn: $controller.simpleBalance)
                    Stepper("Average of top \(controller.simpleBalanceTop) keys", value: $controller.simpleBalanceTop, in: 1...20)
                        .disabled(!controller.simpleBalance)
                    Text("Training frames are shuffled every epoch. Balancing randomly limits common held-key and no-key situations to the average frame count of the most common selected keys. Rare keys are preserved. Validation is balanced once and its selected frames remain fixed across epochs.")
                        .font(.caption).foregroundStyle(.secondary)
                }.workspaceCell(.medium).disabled(controller.running)
                WorkspacePanel(title: "Select keyboard inputs to include", icon: "keyboard") {
                    HStack { EducationInfoButton(topic: "keyboard-classes"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    KeyboardSelectionView(directory: trainer.dataset, selection: $controller.selectedSimpleKeys, selectionDataset: $controller.simpleSelectionDataset)
                }.workspaceCell(.large).disabled(controller.running)
            } else {
            WorkspacePanel(title: "Detector and feature preprocessing", icon: "slider.horizontal.3") {
                    HStack { EducationInfoButton(topic: "detector"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                Picker("Detector", selection: $controller.detector) {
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
                if controller.detector == "custom" {
                    TextField("Absolute .pt weights file", text: $controller.customWeights)
                        .textFieldStyle(.roundedBorder)
                }
                HStack {
                    Text("Minimum confidence: \(Int(controller.confidence * 100))%")
                    Slider(value: $controller.confidence, in: 0.05...0.9, step: 0.05)
                }
                Stepper("Image loading workers: \(controller.detectionWorkers)", value: $controller.detectionWorkers, in: 1...64)
                    .disabled(controller.running)
                Stepper("Detection batch: \(controller.detectionBatch)", value: $controller.detectionBatch, in: 1...512)
                    .disabled(controller.running)
                Text("Parallel image decoding overlaps inference. Ultralytics detectors use batched inference; YOLOPv2 currently processes one image per model call.")
                    .font(.caption).foregroundStyle(.secondary)
                Text("15 boxes per frame, sorted by confidence; only classes actually observed in the dataset remain in the one-hot inputs. Each box has normalized center/size, confidence and presence. YOLOPv2 adds 5 road cross-sections (left/right edge + validity = 15 values). Missing boxes are zero. YOLO weights remain frozen.")
                    .font(.caption).foregroundStyle(.secondary)
                Text("YOLOPv2 converts the road mask to compact boundary samples and lane markings to approximate boxes. Other driving detectors identify traffic objects, not lane geometry. YOLOPv2 uses a dedicated TorchScript adapter and may fall back to CPU on macOS.")
                    .font(.caption).foregroundStyle(.secondary)
            }.workspaceCell(.medium)
            WorkspacePanel(title: "Dense MLP architecture and optimization", icon: "brain.head.profile") {
                    HStack { EducationInfoButton(topic: "mlp"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                TextField("Hidden units (comma-separated)", text: $controller.hidden)
                    .textFieldStyle(.roundedBorder)
                Picker("Dropout", selection: $controller.dropout) {
                    ForEach([0.0, 0.1, 0.2, 0.3, 0.5], id: \.self) { value in
                        Text("\(Int(value * 100))%").tag(value)
                    }
                }
                Picker("Batch size", selection: $controller.batch) {
                    ForEach([16,32,64,128,256], id: \.self) { n in
                        Text(String(n)).tag(n)
                    }
                }
                HStack {
                    EducationLabel(title: "Learning rate", topic: "learning-rate")
                    TextField("0.001", value: $controller.learningRate, format: .number)
                        .textFieldStyle(.roundedBorder)
                }
            }.workspaceCell(.large)
            WorkspacePanel(title: "Select driving keys (MLP outputs)", icon: "slider.horizontal.3") {
                HStack {
                    Button("Arrow keys") { controller.keys = "126,125,123,124,49" }
                    Button("WASD") { controller.keys = "13,1,0,2,49" }
                    Button("IJKL") { controller.keys = "34,40,38,37,49" }
                }
                .buttonStyle(.glass)
                .disabled(controller.running)
                TextField("Accelerate, brake, left, right, handbrake (macOS keycodes)", text: $controller.keys)
                    .textFieldStyle(.roundedBorder)
                    .disabled(controller.running)
                Text("Arrow keys: ↑ 126, ↓ 125, ← 123, → 124. WASD: W 13, S 1, A 0, D 2. IJKL: I 34, K 40, J 38, L 37.")
                    .font(.caption).foregroundStyle(.secondary)
                Text("Choose a preset or enter four or five custom keycodes in accelerate, brake, left, right, handbrake order. Space (49) is automatically added to four-key configurations. Simultaneous keys are supported. Physical gamepads and joysticks are not supported by this keyboard-only MLP.")
                    .font(.caption).foregroundStyle(.secondary)
            }.workspaceCell(.medium)
            }
            WorkspacePanel(title: "Preprocessing and training", icon: "slider.horizontal.3") {
                HStack {
                    Button("Preprocess dataset") {
                        controller.start(command: "prepare", dataset: trainer.dataset, output: trainer.output, python: trainer.python, simple: simple, monitor: trainer)
                    }
                    if !simple {
                        Button("Rebuild preprocessing") {
                            controller.start(command: "prepare", dataset: trainer.dataset, output: trainer.output, python: trainer.python, simple: false, monitor: trainer, forcePreprocess: true)
                        }
                    }
                    Button(simple ? "Train classifier" : "Train MLP", systemImage: "play.fill") {
                        controller.start(command: "train", dataset: trainer.dataset, output: trainer.output, python: trainer.python, simple: simple, monitor: trainer)
                    }
                    .buttonStyle(.glassProminent).controlSize(.large)
                }
                .disabled(trainer.dataset.isEmpty || trainer.output.isEmpty || controller.running)
                if controller.running {
                    Button("Stop preprocessing/training") { controller.stop() }
                }
                if controller.running { ProgressView(value: controller.progress) }
                Text(controller.status).font(.caption)
                if let loss = controller.validationLoss, let train = controller.trainLoss {
                    LabeledContent("Training loss", value: String(format: "%.5f", train))
                    LabeledContent("Validation loss", value: String(format: "%.5f", loss))
                }
                if let accuracy = controller.validationAccuracy {
                    LabeledContent("Validation key accuracy", value: String(format: "%.1f%%", accuracy * 100))
                }
                Text(simple ? "Uses existing PyTorch training dependencies." : "Run once: .venv/bin/python -m pip install -r training/mlp-requirements.txt. On Apple Silicon, PyTorch uses MPS when available.")
                    .font(.caption).foregroundStyle(.secondary)
            }.workspaceCell(.medium)
            if !simple && !controller.previews.isEmpty {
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
            if !controller.lines.isEmpty {
                WorkspacePanel(title: "Process output", icon: "slider.horizontal.3") {
                    ForEach(controller.lines.indices, id: \.self) { index in
                        Text(controller.lines[index]).font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                    }
                }.workspaceCell(.large)
            }
        }
        }
        }
        }

        .sheet(isPresented: Binding(get: { selectedPreview != nil }, set: { if !$0 { selectedPreview = nil } })) {
            VStack {
                if let path = selectedPreview, let image = NSImage(contentsOfFile: path) {
                    Image(nsImage: image).resizable().scaledToFit()
                }
                Button("Close") { selectedPreview = nil }
            }
            .padding().frame(minWidth: 700, minHeight: 450)
        }
    }

    private func chooseFolder(_ update: (URL) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { update(url) }
    }
}

struct KeyboardSelectionView: View {
    let directory: String
    @Binding var selection: Set<Int>?
    @Binding var selectionDataset: String?
    @State private var counts: [Int: Int] = [:]
    @State private var loading = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                HStack { Text("Keyboard classes").font(.headline); EducationInfoButton(topic: "keyboard-classes") }
                Spacer()
                Button("Select all") { selection = Set(counts.keys) }
                Button("Deselect all") { selection = [] }
            }
            if loading { ProgressView("Reading recorded keys…") }
            else if counts.isEmpty { Text("No recorded keyboard keys found.").foregroundStyle(.secondary) }
            else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 116), spacing: 12)], spacing: 12) {
                    ForEach(counts.keys.sorted(), id: \.self) { key in
                        let enabled = selection?.contains(key) ?? true
                        Button {
                            var next = selection ?? Set(counts.keys)
                            if enabled { next.remove(key) } else { next.insert(key) }
                            selection = next
                        } label: {
                            VStack(spacing: 6) {
                                Text(InputFrequencyReader.keyName(key)).font(.title3.bold())
                                Text("\((counts[key] ?? 0).formatted()) presses").font(.caption).monospacedDigit()
                                Image(systemName: enabled ? "checkmark.circle.fill" : "circle").font(.caption)
                            }
                            .foregroundStyle(enabled ? Color.primary : Color.secondary)
                            .frame(maxWidth: .infinity, minHeight: 82)
                            .padding(6)
                            .background(enabled ? Color.accentColor.opacity(0.13) : Color.secondary.opacity(0.06), in: RoundedRectangle(cornerRadius: 9))
                            .overlay(RoundedRectangle(cornerRadius: 9).strokeBorder(enabled ? Color.accentColor : Color.secondary.opacity(0.3), lineWidth: 1))
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.vertical, 8)
                Text("\(selection?.intersection(Set(counts.keys)).count ?? counts.count) of \(counts.count) keys selected. Only selected keys observed in training targets become output classes.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .task(id: directory) {
            counts = [:]
            if selectionDataset != directory {
                selection = nil
                selectionDataset = directory
            }
            guard !directory.isEmpty else { return }
            loading = true
            let path = directory
            let result = await Task.detached(priority: .utility) {
                InputFrequencyReader.keyboardPressCounts(URL(fileURLWithPath: path))
            }.value
            guard !Task.isCancelled else { return }
            counts = result
            loading = false
        }
    }
}
