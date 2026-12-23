import Foundation
import AppKit
import Combine
import Security

struct TrainingPoint: Identifiable {
    var id: Int { epoch }
    let epoch: Int
    let train: Double
    let validation: Double
    let keyboard: Double
    let mouse: Double
    let trainKeyboard: Double?
    let trainMouse: Double?
    let trainMSE: Double?
    let validationMSE: Double?
}


/// Forecast from up to twenty recent completed epochs. This is an extrapolation,
/// not a guarantee of convergence; a plateau or rising loss has no finite ETA.
struct QualityForecast {
    enum Outcome {
        case reached
        case insufficient
        case stalled
        case predicted(Int)
        case uncertain
    }
    let outcome: Outcome
    let epochsRemaining: Int?
    let secondsRemaining: TimeInterval?
    let predictedEpoch: Int?
}

enum QualityForecaster {
    static func predict(points: [TrainingPoint], target: Double, metric: String,
                        secondsPerEpoch: Double?, split: String = "validation") -> QualityForecast {
        func result(_ outcome: QualityForecast.Outcome, _ epochs: Int? = nil,
                    _ finalEpoch: Int? = nil) -> QualityForecast {
            QualityForecast(outcome: outcome, epochsRemaining: epochs,
                            secondsRemaining: epochs.flatMap { count in
                                secondsPerEpoch.flatMap { seconds in
                                    seconds.isFinite && seconds > 0 ? Double(count) * seconds : nil
                                }
                            }, predictedEpoch: finalEpoch)
        }
        guard target.isFinite && target > 0 else { return result(.uncertain) }
        let history = points.sorted { $0.epoch < $1.epoch }.compactMap { point -> (Int, Double)? in
            let value = metric == "mse" ? (split == "train" ? point.trainMSE : point.validationMSE) : (split == "train" ? point.train : point.validation)
            guard let value, value.isFinite, value > 0 else { return nil }
            return (point.epoch, value)
        }
        guard let last = history.last else { return result(.insufficient) }
        if last.1 <= target { return result(.reached, 0, last.0) }
        let recent = Array(history.suffix(20))
        guard recent.count >= 5 else { return result(.insufficient) }
        // Log-space improvements capture multiplicative decay; a robust median
        // suppresses single-epoch spikes. Recent acceleration/deceleration is
        // estimated from the two halves, without fitting the entire history.
        let slopes = zip(recent, recent.dropFirst()).compactMap { first, second -> Double? in
            let gap = second.0 - first.0
            return gap > 0 ? log(first.1 / second.1) / Double(gap) : nil
        }
        guard slopes.count >= 4 else { return result(.insufficient) }
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return sorted.count.isMultiple(of: 2)
                ? (sorted[sorted.count/2-1] + sorted[sorted.count/2]) / 2
                : sorted[sorted.count/2]
        }
        let rate = median(slopes)
        // Compare recent and older local trends, retaining responsiveness when
        // the history grows to twenty epochs.
        let segment = max(2, slopes.count / 3)
        let early = median(Array(slopes.prefix(segment)))
        let late = median(Array(slopes.suffix(segment)))
        guard rate > 0.000001, late > 0 else { return result(.stalled) }
        let deceleration = min(1.0, max(0.0, late / max(early, 0.000001)))
        let effectiveRate = min(rate, late)
        let required = log(last.1 / target)
        guard required.isFinite else { return result(.uncertain) }
        // Exponential slowdown in log-improvement approximates flattening.
        // If projected total future improvement is insufficient, report a
        // plateau instead of inventing an arbitrarily distant ETA.
        let decay = deceleration < 0.98 ? max(0.5, deceleration) : 1.0
        if decay < 1, effectiveRate * decay / (1 - decay) < required {
            return result(.stalled)
        }
        var accumulated = 0.0
        var nextRate = effectiveRate
        for extra in 1...10000 {
            nextRate *= decay
            accumulated += nextRate
            if accumulated >= required {
                return result(.predicted(extra), extra, last.0 + extra)
            }
        }
        return result(.uncertain)
    }
}

struct TrainingPreview: Identifiable {
    var id: String { "\(split)-\(session)-\(sample)" }
    let split: String
    let session: Int
    let sample: Int
    let input: NSImage
    let predicted: NSImage
    let difference: NSImage
}

@MainActor
final class TrainingController: ObservableObject {
    @Published var flipProbability = UserDefaults.standard.double(forKey: "GameAINet.advanced.flipProbability") { didSet { UserDefaults.standard.set(flipProbability, forKey: "GameAINet.advanced.flipProbability") } }
    @Published var flipLeft = UserDefaults.standard.string(forKey: "GameAINet.advanced.flipLeft") ?? "123" { didSet { UserDefaults.standard.set(flipLeft, forKey: "GameAINet.advanced.flipLeft") } }
    @Published var flipRight = UserDefaults.standard.string(forKey: "GameAINet.advanced.flipRight") ?? "124" { didSet { UserDefaults.standard.set(flipRight, forKey: "GameAINet.advanced.flipRight") } }
    @Published var dataset = UserDefaults.standard.string(forKey: "GameAINet.training.dataset") ?? ""
    @Published var output = UserDefaults.standard.string(forKey: "GameAINet.training.output") ?? ""
    @Published var python = UserDefaults.standard.string(forKey: "GameAINet.training.python") ?? ".venv/bin/python"
    @Published var backbone = UserDefaults.standard.string(forKey: "GameAINet.training.backbone") ?? "mobilenet"
    @Published var epochSignalToken = TrainingController.loadEpochSignalToken()
    @Published var epochSignalURL = UserDefaults.standard.string(forKey: "GameAINet.training.epochSignalURL") ?? "https://duszekjk.com"
    @Published var epochSignalProject = UserDefaults.standard.string(forKey: "GameAINet.training.epochSignalProject") ?? "gameainet"
    @Published var epochSignalVersion = UserDefaults.standard.string(forKey: "GameAINet.training.epochSignalVersion") ?? ""
    @Published var epochSignalConnectionStatus = "Not tested"
    @Published var usePretrainedWeights = UserDefaults.standard.object(forKey: "GameAINet.training.usePretrainedWeights") as? Bool ?? true
    @Published var stateClip = UserDefaults.standard.object(forKey: "GameAINet.training.stateClip") as? Double ?? 1.0
    @Published var predictFutureFrames = UserDefaults.standard.bool(forKey: "GameAINet.training.predictFutureFrames")
    @Published var futureDiversityWeight = UserDefaults.standard.object(forKey: "GameAINet.training.futureDiversityWeight") as? Double ?? 0.5
    @Published var futureDiversityThreshold = UserDefaults.standard.object(forKey: "GameAINet.training.futureDiversityThreshold") as? Double ?? 0.2
    @Published var futureDiversityPixels = UserDefaults.standard.object(forKey: "GameAINet.training.futureDiversityPixels") as? Int ?? 128
    @Published var mouseLossScale = UserDefaults.standard.object(forKey: "GameAINet.training.mouseLossScale") as? Double ?? 500.0
    @Published var actionLossScale = UserDefaults.standard.object(forKey: "GameAINet.training.actionLossScale") as? Double ?? 100.0
    @Published var lossMode = UserDefaults.standard.string(forKey: "GameAINet.training.lossMode") ?? "mse"
    @Published var mouseMode = UserDefaults.standard.string(forKey: "GameAINet.training.mouseMode") ?? "auto"
    @Published var currentFrameDropout = UserDefaults.standard.object(forKey: "GameAINet.training.currentFrameDropout") as? Double ?? 0.005
    @Published var controlHistoryDropout = UserDefaults.standard.object(forKey: "GameAINet.training.controlHistoryDropout") as? Double ?? 0.005
    @Published var colorAugmentation = UserDefaults.standard.bool(forKey: "GameAINet.training.colorAugmentation")
    @Published var brightnessAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.brightnessAugmentation") as? Double ?? 0.2
    @Published var contrastAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.contrastAugmentation") as? Double ?? 0.2
    @Published var saturationAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.saturationAugmentation") as? Double ?? 0.2
    @Published var sharpnessAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.sharpnessAugmentation") as? Double ?? 0.25
    @Published var hueAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.hueAugmentation") as? Double ?? 0.02
    static let maximumCacheGiB = max(4, Double(Int((Double(ProcessInfo.processInfo.physicalMemory) / Double(1024 * 1024 * 1024) * 0.8) / 4)) * 4)
    @Published var fusionWidth = UserDefaults.standard.object(forKey: "GameAINet.training.fusionWidth") as? Int ?? 4096
    @Published var actionWidth = UserDefaults.standard.object(forKey: "GameAINet.training.actionWidth") as? Int ?? 1024
    @Published var summaryWidth = UserDefaults.standard.object(forKey: "GameAINet.training.summaryWidth") as? Int ?? 1024
    @Published var totalCacheGiB = UserDefaults.standard.object(forKey: "GameAINet.training.totalCacheGiB") as? Double ?? 40
    @Published var validationCacheGiB = UserDefaults.standard.object(forKey: "GameAINet.training.validationCacheGiB") as? Double ?? 4
    @Published var qualityMetric = UserDefaults.standard.string(forKey: "GameAINet.training.qualityMetric") ?? "mse"
    @Published var qualityTarget = UserDefaults.standard.object(forKey: "GameAINet.training.qualityTarget") as? Double ?? 0.01
    var qualityForecast: QualityForecast {
        let recentDurations = Array(completedEpochTimes.suffix(5))
        let duration = recentDurations.isEmpty ? nil : recentDurations.reduce(0, +) / Double(recentDurations.count)
        return QualityForecaster.predict(points: points, target: qualityTarget,
                                         metric: qualityMetric, secondsPerEpoch: duration)
    }
    var trainingQualityForecast: QualityForecast {
        let recentDurations = Array(completedEpochTimes.suffix(5))
        let duration = recentDurations.isEmpty ? nil : recentDurations.reduce(0, +) / Double(recentDurations.count)
        return QualityForecaster.predict(points: points, target: qualityTarget,
                                         metric: qualityMetric, secondsPerEpoch: duration,
                                         split: "train")
    }
    @Published var selectedAdvancedKeys: Set<Int>? = (UserDefaults.standard.array(forKey: "GameAINet.advanced.selectedKeys") as? [Int]).map { Set($0) } {
        didSet { UserDefaults.standard.set(selectedAdvancedKeys?.sorted(), forKey: "GameAINet.advanced.selectedKeys") }
    }
    @Published var advancedSelectionDataset: String? = UserDefaults.standard.string(forKey: "GameAINet.advanced.selectionDataset") {
        didSet { UserDefaults.standard.set(advancedSelectionDataset, forKey: "GameAINet.advanced.selectionDataset") }
    }
    @Published var resumeTraining = UserDefaults.standard.bool(forKey: "GameAINet.training.resumeTraining")
    @Published var initializationMode = UserDefaults.standard.string(forKey: "GameAINet.training.initializationMode") ?? (UserDefaults.standard.object(forKey: "GameAINet.training.usePretrainedWeights") as? Bool ?? true ? "imagenet" : "random")
    @Published var initializationCheckpoint = UserDefaults.standard.string(forKey: "GameAINet.training.initializationCheckpoint") ?? ""
    @Published var epochs = UserDefaults.standard.object(forKey: "GameAINet.training.epochs") as? Int ?? 20
    @Published var batchSize = UserDefaults.standard.object(forKey: "GameAINet.training.batchSize") as? Int ?? 2
    @Published var prefetchWorkers = UserDefaults.standard.object(forKey: "GameAINet.training.prefetchWorkers") as? Int ?? 2
    @Published var prefetchSteps = UserDefaults.standard.object(forKey: "GameAINet.training.prefetchSteps") as? Int ?? 4
    @Published var videoStreams = UserDefaults.standard.object(forKey: "GameAINet.training.videoStreams") as? Int ?? 2
    @Published var tbpttFrames = UserDefaults.standard.object(forKey: "GameAINet.training.tbpttFrames") as? Int ?? 4
    @Published var profileSteps = UserDefaults.standard.object(forKey: "GameAINet.training.profileSteps") as? Int ?? 8
    @Published var sequenceLength = UserDefaults.standard.object(forKey: "GameAINet.training.sequenceLength") as? Int ?? 8
    @Published var learningRate = UserDefaults.standard.object(forKey: "GameAINet.training.learningRate") as? Double ?? 0.0001
    private var trainingSleepActivity: NSObjectProtocol?
    @Published var running = false {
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
    @Published var status = "Ready"
    @Published var points: [TrainingPoint] = []
    @Published private(set) var distributionKeys: [Int] = []
    @Published private(set) var distributions: [String: [Double]] = [:]
    @Published var galleryPreviews: [TrainingPreview] = []
    @Published var trainingPreviewInput: NSImage?
    @Published var trainingPreviewPredicted: NSImage?
    @Published var trainingPreviewDifference: NSImage?
    @Published var previewInput: NSImage?
    @Published var previewPredicted: NSImage?
    @Published var previewDifference: NSImage?
    @Published var inferenceMedianMs: Double?
    @Published var inferenceP95Ms: Double?
    @Published var targetEpoch = 0
    @Published var currentEpoch = 0
    @Published var phaseProgress = 0.0
    @Published var overallProgress = 0.0
    @Published var epochETA: TimeInterval?
    @Published var totalETA: TimeInterval?
    private var epochStart = Date()
    private var phaseStart = Date()
    private var previousPhase = "train"
    private var trainDuration: TimeInterval?
    private var observedTrainDuration: TimeInterval?
    private var observedValidationDuration: TimeInterval?
    private var lastFrames = 0
    private var lastSample = Date()
    private var secondsPerFrame: Double?
    private var completedEpochTimes: [TimeInterval] = []
    @Published var phase = "train"
    @Published var logLines: [String] = []
    private var process: Process?
    private var pipe: Pipe?
    private var pending = Data()
    private var settingsSubscriptions = Set<AnyCancellable>()

    func testEpochSignalConnection(project: String) async {
        let folder = URL(fileURLWithPath: output).lastPathComponent
        let rawVersion = epochSignalVersion.isEmpty ? folder : epochSignalVersion
        let version = rawVersion.folding(options: .diacriticInsensitive, locale: Locale(identifier: "en_US_POSIX"))
            .lowercased().replacingOccurrences(of: "[^a-z0-9_-]+", with: "-", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        let normalizedProject = project.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedProject.isEmpty, !version.isEmpty, !epochSignalToken.isEmpty else {
            epochSignalConnectionStatus = "Missing project or upload token"
            return
        }
        guard let url = URL(string: epochSignalURL.trimmingCharacters(in: .whitespacesAndNewlines) + "/training/api/heartbeat/"),
              url.scheme == "https" else {
            epochSignalConnectionStatus = "Invalid HTTPS server URL"
            return
        }
        epochSignalConnectionStatus = "Testing connection…"
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 15
        request.setValue("Bearer " + epochSignalToken, forHTTPHeaderField: "Authorization")
        request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        let fields = ["project": normalizedProject, "version": version]
        request.httpBody = fields.map { key, value in
            let escaped = value.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? ""
            return key + "=" + escaped
        }.joined(separator: "&").data(using: .utf8)
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            let body = String(decoding: data.prefix(400), as: UTF8.self)
            epochSignalConnectionStatus = status == 200
                ? "Connected: heartbeat accepted for " + normalizedProject + "/" + version
                : "HTTP " + String(status) + ": " + body
        } catch {
            epochSignalConnectionStatus = "Connection failed: " + error.localizedDescription
        }
    }

    init() {
        let values: [(String, AnyPublisher<Any, Never>)] = [
            ("qualityMetric", $qualityMetric.map { $0 as Any }.eraseToAnyPublisher()),
            ("qualityTarget", $qualityTarget.map { $0 as Any }.eraseToAnyPublisher()),
            ("fusionWidth", $fusionWidth.map { $0 as Any }.eraseToAnyPublisher()),
            ("actionWidth", $actionWidth.map { $0 as Any }.eraseToAnyPublisher()),
            ("summaryWidth", $summaryWidth.map { $0 as Any }.eraseToAnyPublisher()),
            ("totalCacheGiB", $totalCacheGiB.map { $0 as Any }.eraseToAnyPublisher()),
            ("validationCacheGiB", $validationCacheGiB.map { $0 as Any }.eraseToAnyPublisher()),
            ("currentFrameDropout", $currentFrameDropout.map { $0 as Any }.eraseToAnyPublisher()),
            ("controlHistoryDropout", $controlHistoryDropout.map { $0 as Any }.eraseToAnyPublisher()),
            ("colorAugmentation", $colorAugmentation.map { $0 as Any }.eraseToAnyPublisher()),
            ("brightnessAugmentation", $brightnessAugmentation.map { $0 as Any }.eraseToAnyPublisher()),
            ("contrastAugmentation", $contrastAugmentation.map { $0 as Any }.eraseToAnyPublisher()),
            ("saturationAugmentation", $saturationAugmentation.map { $0 as Any }.eraseToAnyPublisher()),
            ("sharpnessAugmentation", $sharpnessAugmentation.map { $0 as Any }.eraseToAnyPublisher()),
            ("hueAugmentation", $hueAugmentation.map { $0 as Any }.eraseToAnyPublisher()),
            ("dataset", $dataset.map { $0 as Any }.eraseToAnyPublisher()),
            ("output", $output.map { $0 as Any }.eraseToAnyPublisher()),
            ("python", $python.map { $0 as Any }.eraseToAnyPublisher()),
            ("backbone", $backbone.map { $0 as Any }.eraseToAnyPublisher()),
            ("initializationMode", $initializationMode.map { $0 as Any }.eraseToAnyPublisher()),
            ("resumeTraining", $resumeTraining.map { $0 as Any }.eraseToAnyPublisher()),
            ("usePretrainedWeights", $usePretrainedWeights.map { $0 as Any }.eraseToAnyPublisher()),
            ("initializationCheckpoint", $initializationCheckpoint.map { $0 as Any }.eraseToAnyPublisher()),
            ("epochSignalURL", $epochSignalURL.map { $0 as Any }.eraseToAnyPublisher()),
            ("epochSignalToken", $epochSignalToken.map { $0 as Any }.eraseToAnyPublisher()),
            ("epochSignalProject", $epochSignalProject.map { $0 as Any }.eraseToAnyPublisher()),
            ("epochSignalVersion", $epochSignalVersion.map { $0 as Any }.eraseToAnyPublisher()),
            ("stateClip", $stateClip.map { $0 as Any }.eraseToAnyPublisher()),
            ("predictFutureFrames", $predictFutureFrames.map { $0 as Any }.eraseToAnyPublisher()),
            ("futureDiversityWeight", $futureDiversityWeight.map { $0 as Any }.eraseToAnyPublisher()),
            ("futureDiversityThreshold", $futureDiversityThreshold.map { $0 as Any }.eraseToAnyPublisher()),
            ("futureDiversityPixels", $futureDiversityPixels.map { $0 as Any }.eraseToAnyPublisher()),
            ("mouseLossScale", $mouseLossScale.map { $0 as Any }.eraseToAnyPublisher()),
            ("actionLossScale", $actionLossScale.map { $0 as Any }.eraseToAnyPublisher()),
            ("prefetchWorkers", $prefetchWorkers.map { $0 as Any }.eraseToAnyPublisher()),
            ("lossMode", $lossMode.map { $0 as Any }.eraseToAnyPublisher()),
            ("mouseMode", $mouseMode.map { $0 as Any }.eraseToAnyPublisher()),
            ("epochs", $epochs.map { $0 as Any }.eraseToAnyPublisher()),
            ("batchSize", $batchSize.map { $0 as Any }.eraseToAnyPublisher()),
            ("prefetchSteps", $prefetchSteps.map { $0 as Any }.eraseToAnyPublisher()),
            ("videoStreams", $videoStreams.map { $0 as Any }.eraseToAnyPublisher()),
            ("tbpttFrames", $tbpttFrames.map { $0 as Any }.eraseToAnyPublisher()),
            ("profileSteps", $profileSteps.map { $0 as Any }.eraseToAnyPublisher()),
            ("sequenceLength", $sequenceLength.map { $0 as Any }.eraseToAnyPublisher()),
            ("learningRate", $learningRate.map { $0 as Any }.eraseToAnyPublisher())
        ]
        for (key, publisher) in values {
            publisher.dropFirst().sink { value in
                UserDefaults.standard.set(value, forKey: "GameAINet.training." + key)
            }.store(in: &settingsSubscriptions)
        }
    }

    // Keep the shared output root unchanged for Simple and MLP training.
    var advancedOutput: URL {
        URL(fileURLWithPath: output).appendingPathComponent("advanced", isDirectory: true)
    }

    func restoreMetrics() {
        guard !output.isEmpty else { points = []; return }
        let url = advancedOutput.appendingPathComponent("metrics.csv")
        guard let content = try? String(contentsOf: url, encoding: .utf8) else {
            points = []
            return
        }
        let lines = content.split(whereSeparator: \.isNewline).map(String.init)
        guard let header = lines.first?.split(separator: ",", omittingEmptySubsequences: false).map(String.init) else {
            points = []
            return
        }
        let columns = Dictionary(uniqueKeysWithValues: header.enumerated().map { ($0.element, $0.offset) })
        var restored: [Int: TrainingPoint] = [:]
        for line in lines.dropFirst() {
            let fields = line.split(separator: ",", omittingEmptySubsequences: false).map(String.init)
            func number(_ key: String) -> Double? {
                guard let index = columns[key], index < fields.count else { return nil }
                return Double(fields[index])
            }
            guard let epochValue = number("epoch"),
                  let epoch = Int(exactly: epochValue),
                  let train = number("train_loss"),
                  let validation = number("val_loss") else { continue }
            restored[epoch] = TrainingPoint(
                epoch: epoch, train: train, validation: validation,
                keyboard: number("keyboard_loss") ?? 0,
                mouse: number("mouse_loss") ?? 0,
                trainKeyboard: number("train_keyboard_loss"),
                trainMouse: number("train_mouse_loss"),
                trainMSE: number("train_unweighted_mse"),
                validationMSE: number("val_unweighted_mse"))
        }
        points = restored.values.sorted { $0.epoch < $1.epoch }
    }

    private static func loadEpochSignalToken() -> String {
        let defaultsKey = "GameAINet.training.epochSignalToken"
        // A stored value, including an intentionally empty one, takes precedence.
        // Never consult Keychain again after preferences have been initialized.
        if let stored = UserDefaults.standard.string(forKey: defaultsKey) {
            return stored
        }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "com.duszekjk.gameainet.epochsignal",
            kSecAttrAccount as String: "upload-token",
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne
        ]
        var result: CFTypeRef?
        let token: String
        if SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess,
           let data = result as? Data, let value = String(data: data, encoding: .utf8) {
            token = value
        } else {
            token = ""
        }
        // Persist the migration result so a missing or denied Keychain entry
        // does not cause authorization prompts on every subsequent launch.
        UserDefaults.standard.set(token, forKey: defaultsKey)
        return token
    }

    private var autoResumePending = false

    func start() {
        guard !running else { return }
        autoResumePending = !resumeTraining
        guard videoStreams >= 0 && videoStreams < batchSize && tbpttFrames >= 1 else {
            status = "Video-only streams must be fewer than batch size; TBPTT must be positive."
            return
        }
        guard totalCacheGiB.isFinite && validationCacheGiB.isFinite && totalCacheGiB >= 0 && totalCacheGiB <= Self.maximumCacheGiB && validationCacheGiB >= 0 && validationCacheGiB <= totalCacheGiB else {
            status = "Image cache allocation exceeds the selected total or the system RAM limit."
            return
        }
        guard [1024,2048,3072,4096].contains(fusionWidth) && [256,512,768,1024].contains(actionWidth) && [256,512,768,1024].contains(summaryWidth) else {
            status = "Invalid network width selection."
            return
        }
        guard prefetchSteps >= 0 && profileSteps >= 0 else {
            status = "Prefetch and profiling steps cannot be negative."
            return
        }
        guard stateClip.isFinite && stateClip > 0 else {
            status = "Recurrent input clip must be positive and finite."
            return
        }
        if !resumeTraining && (initializationMode == "core" || initializationMode == "full") && !FileManager.default.fileExists(atPath: initializationCheckpoint) {
            status = "Choose an existing checkpoint file for transfer initialization."
            return
        }
        if resumeTraining && !FileManager.default.fileExists(atPath: advancedOutput.appendingPathComponent("latest.pt").path) {
            status = "Cannot resume: latest.pt is missing from the output directory."
            return
        }
        guard !dataset.isEmpty, !output.isEmpty else {
            status = "Choose a dataset and output folder."
            return
        }
        guard currentFrameDropout.isFinite && (0..<1).contains(currentFrameDropout) && controlHistoryDropout.isFinite && (0..<1).contains(controlHistoryDropout) else {
            status = "Structured dropout probabilities must be between 0 and 1"
            return
        }
        guard mouseLossScale.isFinite && mouseLossScale > 0 else {
            status = "Mouse loss scale must be positive and finite"
            return
        }
        guard actionLossScale.isFinite && actionLossScale > 0 else {
            status = "Action loss scale must be positive and finite"
            return
        }
        let script = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("training/train.py")
        guard FileManager.default.fileExists(atPath: script.path) else {
            status = "Training script not found: \(script.path)"
            return
        }
        let process = Process()
        let pipe = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        let interpreter = python == ".venv/bin/python" ? script.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".venv/bin/python").path : python
        guard python != ".venv/bin/python" || FileManager.default.isExecutableFile(atPath: interpreter) else {
            status = "Python environment missing. Run: bash training/setup.sh"
            return
        }
        process.arguments = [interpreter, "-u", script.path,
                             "--dataset", dataset, "--output", advancedOutput.path,
                             "--backbone", backbone, "--mouse", mouseMode,
                             "--fusion-width", String(fusionWidth), "--action-width", String(actionWidth),
                             "--summary-width", String(summaryWidth),
                             "--epochs", String(epochs), "--batch", String(batchSize),
                             "--lr", String(learningRate), "--sequence", String(sequenceLength),
                             "--loss", lossMode, "--action-loss-scale", String(actionLossScale),
                              "--mouse-loss-scale", String(mouseLossScale),
                              "--current-frame-dropout", String(currentFrameDropout),
                              "--control-history-dropout", String(controlHistoryDropout),
                              "--state-clip", String(stateClip),
                             "--training-cache-gib", String(totalCacheGiB - validationCacheGiB),
                             "--validation-cache-gib", String(validationCacheGiB),
                              "--prefetch-steps", String(prefetchSteps),
                              "--prefetch-workers", String(prefetchWorkers),
                             "--profile-steps", String(profileSteps),
                             "--video-streams", String(videoStreams),
                             "--tbptt-frames", String(tbpttFrames)]
        if !epochSignalURL.isEmpty {
            process.arguments?.append(contentsOf: ["--epochsignal-url", epochSignalURL,
                "--epochsignal-project", epochSignalProject,
                "--epochsignal-version", epochSignalVersion])
        }
        if !resumeTraining {
            process.arguments?.append(contentsOf: ["--init-mode", initializationMode])
            if initializationMode == "core" || initializationMode == "full" {
                process.arguments?.append(contentsOf: ["--init-checkpoint", initializationCheckpoint])
            }
        }
        if colorAugmentation && flipProbability > 0 {
            process.arguments?.append(contentsOf: ["--horizontal-flip", String(flipProbability), "--flip-left", flipLeft, "--flip-right", flipRight])
        }
        if colorAugmentation {
            process.arguments?.append(contentsOf: ["--color-augmentation",
                "--brightness",String(brightnessAugmentation),
                "--contrast",String(contrastAugmentation),
                "--saturation",String(saturationAugmentation),
                "--sharpness",String(sharpnessAugmentation),
                "--hue",String(hueAugmentation)])
        }
        if predictFutureFrames {
            process.arguments?.append(contentsOf: [
                "--future-frames",
                "--future-diversity-weight", String(futureDiversityWeight),
                "--future-diversity-threshold", String(futureDiversityThreshold),
                "--future-diversity-pixels", String(futureDiversityPixels)
            ])
        }
        if !resumeTraining && initializationMode != "full", advancedSelectionDataset == dataset, let keys = selectedAdvancedKeys {
            process.arguments?.append(contentsOf: ["--keys", keys.sorted().map(String.init).joined(separator: ",")])
        }
        if resumeTraining { process.arguments?.append("--resume") }
        process.standardOutput = pipe
        process.standardError = pipe
        self.process = process
        self.pipe = pipe
        pending = Data()
        distributionKeys = []
        distributions = [:]
        if resumeTraining { restoreMetrics() } else { points = [] }
        galleryPreviews = []
        trainingPreviewInput = nil
        trainingPreviewPredicted = nil
        trainingPreviewDifference = nil
        previewInput = nil
        previewPredicted = nil
        previewDifference = nil
        logLines = []
        currentEpoch = 0
        targetEpoch = epochs
        inferenceMedianMs = nil
        inferenceP95Ms = nil
        phaseProgress = 0
        overallProgress = 0
        epochETA = nil
        totalETA = nil
        completedEpochTimes.removeAll()
        trainDuration = nil
        observedTrainDuration = nil
        observedValidationDuration = nil
        secondsPerFrame = nil
        lastFrames = 0
        epochStart = Date()
        phaseStart = epochStart
        lastSample = epochStart
        previousPhase = "train"
        phase = "train"
        if !epochSignalURL.isEmpty {
            if !epochSignalToken.isEmpty {
                var environment = ProcessInfo.processInfo.environment
                environment["EPOCHSIGNAL_TOKEN"] = epochSignalToken
                process.environment = environment
            }
        }
        do {
            try process.run()
            running = true
            status = "Training…"
            pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let bytes = handle.availableData
                guard !bytes.isEmpty else { return }
                Task { @MainActor in self?.consume(bytes) }
            }
            process.terminationHandler = { [weak self] finished in
                Task { @MainActor in
                    self?.pipe?.fileHandleForReading.readabilityHandler = nil
                    self?.running = false
                    self?.status = finished.terminationStatus == 0 ? "Training finished" : "Training stopped (exit \(finished.terminationStatus))"
                    self?.process = nil
                }
            }
        } catch {
            status = "Could not start Python: \(error.localizedDescription)"
            self.process = nil
        }
    }

    private func consume(_ data: Data) {
        pending.append(data)
        while let end = pending.firstIndex(of: 10) {
            let line = String(decoding: pending.prefix(upTo: end), as: UTF8.self)
            pending.removeSubrange(...end)
            guard !line.isEmpty else { continue }
            if let payload = line.data(using: .utf8),
               let json = (try? JSONSerialization.jsonObject(with: payload)) as? [String: Any] {
                switch json["kind"] as? String {
                case "distribution":
                    distributionKeys = json["keys"] as? [Int] ?? []
                    distributions = json["series"] as? [String: [Double]] ?? [:]
                case "epoch":
                    let point = TrainingPoint(epoch: json["epoch"] as? Int ?? 0,
                        train: json["train_loss"] as? Double ?? 0,
                        validation: json["val_loss"] as? Double ?? 0,
                        keyboard: json["keyboard_loss"] as? Double ?? 0,
                        mouse: json["mouse_loss"] as? Double ?? 0,
                        trainKeyboard: json["train_keyboard_loss"] as? Double,
                        trainMouse: json["train_mouse_loss"] as? Double,
                        trainMSE: json["train_unweighted_mse"] as? Double,
                        validationMSE: json["val_unweighted_mse"] as? Double)
                    if autoResumePending && point.epoch > 0 && FileManager.default.fileExists(atPath: advancedOutput.appendingPathComponent("latest.pt").path) {
                        resumeTraining = true
                        autoResumePending = false
                    }
                    targetEpoch = json["epochs"] as? Int ?? targetEpoch
                    let now = Date()
                    completedEpochTimes.append(now.timeIntervalSince(epochStart))
                    epochStart = now
                    phaseStart = now
                    trainDuration = nil
                    previousPhase = "train"
                    currentEpoch = point.epoch
                    phaseProgress = 1
                    overallProgress = Double(point.epoch) / Double(max(1, targetEpoch))
                    epochETA = 0
                    totalETA = completedEpochTimes.reduce(0,+) / Double(completedEpochTimes.count) * Double(max(0,targetEpoch-point.epoch))
                    points.removeAll { $0.epoch == point.epoch }
                    points.append(point)
                    points.sort { $0.epoch < $1.epoch }
                    status = "Epoch \(point.epoch)/\(targetEpoch)"
                case "preview":
                    if let input = json["input"] as? String, let predicted = json["predicted"] as? String,
                       let difference = json["difference"] as? String,
                       let inputImage = NSImage(contentsOfFile: input),
                       let predictedImage = NSImage(contentsOfFile: predicted),
                       let differenceImage = NSImage(contentsOfFile: difference) {
                        let split = json["split"] as? String ?? "val"
                        let session = json["session"] as? Int ?? 1
                        let sample = json["sample"] as? Int ?? 1
                        let entry = TrainingPreview(split: split, session: session, sample: sample,
                                                   input: inputImage, predicted: predictedImage, difference: differenceImage)
                        galleryPreviews.removeAll { $0.id == entry.id }
                        galleryPreviews.append(entry)
                        galleryPreviews.sort {
                            ($0.split, $0.session, $0.sample) < ($1.split, $1.session, $1.sample)
                        }
                        if split == "train" && session == 1 && sample == 1 {
                            trainingPreviewInput = inputImage
                            trainingPreviewPredicted = predictedImage
                            trainingPreviewDifference = differenceImage
                        } else if split == "val" && session == 1 && sample == 1 {
                            previewInput = inputImage
                            previewPredicted = predictedImage
                            previewDifference = differenceImage
                        }
                    }
                case "inference_benchmark":
                    inferenceMedianMs = json["median_ms"] as? Double
                    inferenceP95Ms = json["p95_ms"] as? Double
                case "progress":
                    let now = Date()
                    let newPhase = json["phase"] as? String ?? "train"
                    let newEpoch = json["epoch"] as? Int ?? currentEpoch
                    targetEpoch = json["epochs"] as? Int ?? targetEpoch
                    let frames = json["frames"] as? Int ?? 0
                    let total = max(1,json["total"] as? Int ?? 1)
                    if newEpoch != currentEpoch && currentEpoch > 0 {
                        epochStart = now
                        trainDuration = nil
                    }
                    if newPhase != previousPhase || newEpoch != currentEpoch {
                        if newPhase != previousPhase {
                            let duration = now.timeIntervalSince(phaseStart)
                            if previousPhase == "train" {
                                trainDuration = duration
                                observedTrainDuration = duration
                            } else {
                                observedValidationDuration = duration
                            }
                        }
                        phaseStart = now
                        secondsPerFrame = nil
                        lastFrames = frames
                        lastSample = now
                        previousPhase = newPhase
                    } else {
                        let deltaFrames = frames - lastFrames
                        let deltaTime = now.timeIntervalSince(lastSample)
                        if deltaFrames > 0 && deltaTime > 0 {
                            let sample = deltaTime / Double(deltaFrames)
                            if sample.isFinite && sample > 0 {
                                secondsPerFrame = secondsPerFrame.map { 0.7*$0 + 0.3*sample } ?? sample
                            }
                        }
                        lastFrames = frames
                        lastSample = now
                    }
                    phase = newPhase
                    currentEpoch = newEpoch
                    phaseProgress = min(1,max(0,Double(frames)/Double(total)))
                    // Progress already gives a measurable fraction of the current
                    // phase. Estimate from elapsed time even when individual progress
                    // updates are sparse or no epoch-completion event was received.
                    let elapsedPhase = max(0, now.timeIntervalSince(phaseStart))
                    let phaseRateEstimate: TimeInterval? = phaseProgress > 0 && elapsedPhase > 0
                        ? elapsedPhase * (1 - phaseProgress) / phaseProgress : nil
                    let phaseRemaining = secondsPerFrame.map { $0 * Double(max(0,total-frames)) } ?? phaseRateEstimate
                    let trainEstimate = trainDuration ?? observedTrainDuration
                    let validationEstimate = observedValidationDuration
                    if newPhase == "train" {
                        epochETA = phaseRemaining.flatMap { remaining in validationEstimate.map { remaining + $0 } }
                    } else {
                        epochETA = phaseRemaining
                    }
                    if let trainEstimate, let validationEstimate, trainEstimate + validationEstimate > 0 {
                        let fraction = newPhase == "train"
                            ? phaseProgress * trainEstimate / (trainEstimate + validationEstimate)
                            : (trainEstimate + phaseProgress*validationEstimate)/(trainEstimate + validationEstimate)
                        overallProgress = (Double(max(0,newEpoch-1))+fraction)/Double(max(1,targetEpoch))
                    } else {
                        overallProgress = Double(max(0,newEpoch-1))/Double(max(1,targetEpoch))
                    }
                    let epochEstimate: TimeInterval? = completedEpochTimes.isEmpty
                        ? (trainEstimate.flatMap { train in validationEstimate.map { train + $0 } }
                           ?? (phaseProgress > 0 && elapsedPhase > 0
                               ? elapsedPhase / phaseProgress + (newPhase == "train" ? (validationEstimate ?? 0) : (trainEstimate ?? 0))
                               : nil))
                        : completedEpochTimes.suffix(3).reduce(0,+)/Double(min(3,completedEpochTimes.count))
                    // Progress reports may be too sparse to estimate seconds/frame.
                    // Completed epochs still provide a usable ETA independently.
                    if epochETA == nil, let epochEstimate {
                        epochETA = max(0, epochEstimate - now.timeIntervalSince(epochStart))
                    }
                    // If the phase is measurable, ETA must not remain nil merely
                    // because a previous phase's duration was never observed.
                    if epochETA == nil { epochETA = phaseRemaining }
                    totalETA = epochEstimate.map { average in
                        (epochETA ?? max(0, average - now.timeIntervalSince(epochStart)))
                            + average * Double(max(0, targetEpoch - newEpoch))
                    }
                    status = "Epoch \(currentEpoch)/\(targetEpoch) · \(phase == "train" ? "Training" : "Validation") · \(Int(phaseProgress * 100))%"
                case "error":
                    logLines.append(json["message"] as? String ?? line)
                    if let traceback = json["traceback"] as? String { logLines.append(traceback) }
                case "info", "done":
                    logLines.append(json["message"] as? String ?? line)
                default: logLines.append(line)
                }
            } else {
                logLines.append(line)
            }
            if logLines.count > 100 { logLines.removeFirst(logLines.count - 100) }
        }
    }

    func stop() {
        guard let process, process.isRunning else { return }
        status = "Stopping…"
        process.interrupt()
    }

    /// Closing the window must not leave an orphaned Python trainer.
    /// SIGTERM is used for immediate shutdown; normal Stop remains SIGINT.
    func stopForWindowClose() {
        guard let process, process.isRunning else { return }
        status = "Stopping training because the window closed…"
        process.terminate()
    }
}
