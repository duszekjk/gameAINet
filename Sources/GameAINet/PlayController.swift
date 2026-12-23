import AVFoundation
import AppKit
import CoreGraphics
import CoreImage
import Foundation
import ScreenCaptureKit

struct PlayAction: Decodable {
    let kind: String
    let confidence: Double?
    let code: Int?
    let down: Bool?
    let delay: Double
    let dx: Double?
    let dy: Double?
}
private struct PlayResponse: Decodable {
    let kind: String
    let mouse_mode: String?
    let actions: [PlayAction]?
    let message: String?
    let mouse_probability: Double?
    let mouse_raw_delay: Double?
    let mouse_count: Int?
    let speed_kmh: Double?
    let predicted_speed_kmh: Double?
    let speed_status: String?
    let keys: [Int]?
    let key_probabilities: [String: Double]?
    let key_thresholds: [String: Double]?
    let desired_keys: [Int]?
    let no_key_probability: Double?
}

struct PlayMouseSample: Identifiable {
    let timestamp: TimeInterval
    let id: Int
    let dx: Double
    let dy: Double
}

@MainActor
final class PlayController: NSObject, ObservableObject, SCStreamOutput, SCStreamDelegate {
    @Published var targets: [CaptureTarget] = []
    @Published var selectedTargetID = ""
    @Published var checkpoint = ""
    @Published var keyConfidenceThreshold = UserDefaults.standard.object(forKey: "GameAINet.play.keyConfidenceThreshold") as? Double ?? 0.7
    @Published var python = ".venv/bin/python"
    @Published var status = "Select a game window and a trained checkpoint."
    @Published var running = false
    @Published var humanTakeover = false
    @Published var automaticHumanOverride = false
    @Published var correctionSessionURL: URL?
    var correctionDestination: URL?
    var speedSession: URL?
    @Published var unlimitedInferenceFPS = UserDefaults.standard.object(forKey: "GameAINet.play.unlimitedInferenceFPS") as? Bool ?? true {
        didSet { UserDefaults.standard.set(unlimitedInferenceFPS, forKey: "GameAINet.play.unlimitedInferenceFPS") }
    }
    var singleFramePlayback = false
    private var unlockedPlayback = false
    private let maximumInferenceFPS = 60.0
    private let minimumKeyStateDuration = 0.25
    private var lastKeyTransition: [Int: TimeInterval] = [:]
    @Published private(set) var deferredKeyTransitions = 0
    private var lastPreRollCapture = 0.0
    @Published var speedLimiterEnabled = UserDefaults.standard.object(forKey: "GameAINet.play.speedLimiterEnabled") as? Bool ?? true {
        didSet { UserDefaults.standard.set(speedLimiterEnabled, forKey: "GameAINet.play.speedLimiterEnabled") }
    }
    @Published var speedLimit = UserDefaults.standard.object(forKey: "GameAINet.play.speedLimit") as? Double ?? 50 {
        didSet { UserDefaults.standard.set(speedLimit, forKey: "GameAINet.play.speedLimit") }
    }
    @Published var recoveryEnabled = UserDefaults.standard.object(forKey: "GameAINet.play.recoveryEnabled") as? Bool ?? true {
        didSet { UserDefaults.standard.set(recoveryEnabled, forKey: "GameAINet.play.recoveryEnabled") }
    }
    @Published var recoveryWait = UserDefaults.standard.object(forKey: "GameAINet.play.recoveryWait") as? Double ?? 15 {
        didSet { UserDefaults.standard.set(recoveryWait, forKey: "GameAINet.play.recoveryWait") }
    }
    @Published var recoveryPulse = UserDefaults.standard.object(forKey: "GameAINet.play.recoveryPulse") as? Double ?? 0.5 {
        didSet { UserDefaults.standard.set(recoveryPulse, forKey: "GameAINet.play.recoveryPulse") }
    }
    private var takeoverTap: CFMachPort?
    private var takeoverSource: CFRunLoopSource?
    private var correctionEvents: EventLog?
    private var correctionFrames: EventLog?
    private var correctionMonitor: InputMonitor?
    private var correctionFrameDirectory: URL?
    private var correctionStart: TimeInterval = 0
    private var correctionIndex = 0
    private var correctionLastFrame: TimeInterval = 0
    private var correctionFrameSize = CGSize.zero
    @Published var latestLatencyMs = 0.0
    @Published var meanLatencyMs = 0.0
    @Published var maxLatencyMs = 0.0
    @Published var p95LatencyMs = 0.0
    @Published var actualInferenceFPS = 0.0
    private var latencySumMs = 0.0
    private var latencyCount = 0
    private var latencyHistogram: [Int: Int] = [:]
    private var throughputTimes: [Double] = []
    private var lastPerformanceRefresh = 0.0

    private func recordPerformance(at now: Double) {
        guard lastRequestTime > 0 else { return }
        let ms = max(0, (now-lastRequestTime)*1000)
        latestLatencyMs = ms
        latencyCount += 1
        latencySumMs += ms
        meanLatencyMs = latencySumMs / Double(latencyCount)
        maxLatencyMs = max(maxLatencyMs, ms)
        latencyHistogram[Int(ms.rounded(.up)), default: 0] += 1
        throughputTimes.append(now)
        refreshThroughput(at: now)
        if now-lastPerformanceRefresh >= 0.5 || latencyCount == 1 {
            lastPerformanceRefresh = now
            let rank = Int(ceil(Double(latencyCount)*0.95))
            var cumulative = 0
            for bucket in latencyHistogram.keys.sorted() {
                cumulative += latencyHistogram[bucket, default: 0]
                if cumulative >= rank { p95LatencyMs = Double(bucket); break }
            }
        }
    }

    private func refreshThroughput(at now: Double) {
        throughputTimes.removeAll { now-$0 > 5 }
        if let first = throughputTimes.first, throughputTimes.count > 1 {
            actualInferenceFPS = Double(throughputTimes.count-1) / max(0.001, now-first)
        } else {
            actualInferenceFPS = 0
        }
    }

    @Published var predictions = 0
    @Published var capturedFrames = 0
    @Published var accelerationKey = UserDefaults.standard.object(forKey: "GameAINet.play.accelerationKey") as? Int ?? 126 { didSet { UserDefaults.standard.set(accelerationKey, forKey: "GameAINet.play.accelerationKey") } }
    @Published var brakeKey = UserDefaults.standard.object(forKey: "GameAINet.play.brakeKey") as? Int ?? 125 { didSet { UserDefaults.standard.set(brakeKey, forKey: "GameAINet.play.brakeKey") } }
    private var stationarySince: Double?
    private var recoveryUntil = 0.0
    private var lastValidSpeedTime: Double?
    private var recoveryOwnsAcceleration = false
    @Published var speedKmh: Double?
    @Published var predictedSpeedKmh: Double?
    @Published var speedStatus = "Waiting for OCR"
    @Published var executedActions = 0
    @Published var suppressedActions = 0
    @Published var cancelledActions = 0
    @Published var duplicateActions = 0
    @Published var plannedActions: [PlayAction] = []
    @Published var activeKeys: [Int] = []
    @Published var modelKeys: [Int] = []
    @Published var dynamicThresholdEnabled = true
    @Published var dynamicThreshold: Double = 0.7
    @Published private(set) var predictionThreshold: Double = 0.7
    private var inactivePredictionFrames = 2
    private func adaptiveActions(_ actions: [PlayAction]) -> [PlayAction] {
        guard dynamicThresholdEnabled else { dynamicThreshold = keyConfidenceThreshold; predictionThreshold = keyConfidenceThreshold; return actions }
        let base = keyConfidenceThreshold
        let age = inactivePredictionFrames
        dynamicThreshold = max(0, min(1, age < 2 ? base + 0.10 * (1 - Double(age)/2) : base - 0.01 * Double(age-2)))
        predictionThreshold = dynamicThreshold
        inactivePredictionFrames = min(age + 1, 10000)
        let candidates = keyProbabilities.compactMap { entry -> (Int, Double)? in
            guard let code = Int(entry.key), (0...127).contains(code), entry.value.isFinite else { return nil }
            return (code, entry.value)
        }.sorted { $0.1 > $1.1 }
        // State classifiers report every key's probability, even when the worker
        // omitted a transition. Reconcile against actual held keys here.
        if singleFramePlayback && !candidates.isEmpty {
            let simultaneous = UserDefaults.standard.object(forKey: "GameAINet.simple.simultaneous") as? Bool ?? true
            let includeNone = UserDefaults.standard.object(forKey: "GameAINet.simple.includeNone") as? Bool ?? true
            var selected = candidates.filter { $0.1 >= predictionThreshold }
            if !simultaneous {
                selected = Array(selected.prefix(1))
                if selected.isEmpty && !includeNone, let best = candidates.first { selected = [best] }
            }
            let target = Set(selected.map { $0.0 })
            var result = actions.filter { $0.kind != "key" }
            for (code, probability) in candidates {
                let down = target.contains(code)
                if down != heldKeys.contains(code) {
                    result.append(PlayAction(kind: "key", confidence: down ? probability : 1 - probability, code: code, down: down, delay: 0, dx: nil, dy: nil))
                }
            }
            return result
        }
        var result = actions.filter { action in
            if action.down == false { return true }
            let confidence = action.confidence ?? action.code.flatMap { keyProbabilities[String($0)] }
            return confidence.map { $0 >= predictionThreshold } ?? true
        }
        if !result.contains(where: { $0.down == true || $0.kind == "move" }),
           let best = candidates.first(where: { !heldKeys.contains($0.0) }), best.1 >= predictionThreshold {
            result.append(PlayAction(kind: "key", confidence: best.1, code: best.0, down: true, delay: 0, dx: nil, dy: nil))
        }
        return result
    }
    @Published var keyProbabilities: [String: Double] = [:]
    @Published var keyThresholds: [String: Double] = [:]
    @Published var desiredKeys: [Int] = []
    @Published var noKeyProbability: Double?
    @Published var manualTestStatus = ""
    private var manualTestTask: Task<Void, Never>?

    func testKey(_ code: Int) {
        guard running, !humanTakeover, manualTestTask == nil else { return }
        let token = generation
        manualTestStatus = "Focusing game for key test…"
        if gamePID != 0 {
            NSRunningApplication(processIdentifier: gamePID)?.activate(options: [])
        }
        manualTestTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer { self.manualTestTask = nil }
            try? await Task.sleep(nanoseconds: 300_000_000)
            guard !Task.isCancelled, self.generation == token, self.running else { return }
            self.scheduled?.cancel()
            self.scheduledPendingCount = 0
            let before = self.executedActions
            self.execute(PlayAction(kind: "key", confidence: 1, code: code, down: true, delay: 0, dx: nil, dy: nil))
            let sent = self.executedActions > before
            try? await Task.sleep(nanoseconds: 250_000_000)
            guard !Task.isCancelled, self.generation == token else { return }
            self.execute(PlayAction(kind: "key", confidence: 1, code: code, down: false, delay: 0, dx: nil, dy: nil))
            self.manualTestStatus = sent ? "Test key sent" : "Test key blocked or already held"
        }
    }
    @Published var heldKeyConfidence: [Int: Double] = [:]
    @Published var activeButtons: [Int] = []
    @Published var heldButtonConfidence: [Int: Double] = [:]
    @Published var mouseSamples: [PlayMouseSample] = []
    @Published var mousePredictionStatus = "No mouse prediction yet"
    @Published var inferenceState = "Idle"
    @Published var focusState = "Not running"
    @Published var lastExecuted = "None"
    @Published var predictionAge = "Never"
    @Published var stuckStatus = "Waiting for predictions"
    @Published var recoveryActions = 0
    private var lastPredictionTime = 0.0
    private var previousPredictionSignature: String?
    private var unchangedSince = 0.0
    private var lastRecoveryTime = 0.0
    private var lastRequestTime = 0.0
    private var mouseSampleID = 0
    private var monitorTask: Task<Void, Never>?
    private var workerError = ""

    private var stream: SCStream?
    private var process: Process?
    private var input: FileHandle?
    private var output: FileHandle?
    private var pending = Data()
    private var waitingForPrediction = false
    private var workerReady = false
    private var generation = 0
    private var scheduled: Task<Void, Never>?
    private var scheduledPendingCount = 0
    private var heldKeys = Set<Int>()
    private var heldButtons = Set<Int>()
    private var history: [(code: String, down: Bool, time: TimeInterval)] = []
    private var mouseHistory: [(dx: Double, dy: Double, time: TimeInterval)] = []
    private var frameURL: URL?
    // Real captured JPEG frames retained for correction-session pre-roll, not neural features.
    private var visualPreRoll: [(time: TimeInterval, jpeg: Data)] = []
    private let visualPreRollSeconds: TimeInterval = 180
    private let visualPreRollMaximumFrames = 900
    var captureConfiguration = RecorderConfiguration()
    private var activeCaptureArea: CaptureArea = .window
    private var gamePID: pid_t = 0
    private var startedAt: TimeInterval = 0
    private var windowFrame = CGRect.zero
    private var mouseMode = "cursor"
    private var lastCapture: TimeInterval = 0
    private let imageContext = CIContext()

    private struct RememberedGame: Codable {
        let bundleID: String
        let applicationPath: String?
        let title: String?
    }

    /// Resolve a persistent project target, never a stale window ID.
    func prepareGame(projectID: String, selectedID: String, preferSelection: Bool = false) async -> Bool {
        let key = "GameAINet.play.game." + projectID
        let saved = UserDefaults.standard.data(forKey: key).flatMap {
            try? JSONDecoder().decode(RememberedGame.self, from: $0)
        }
        func windows() async throws -> [SCWindow] {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            return content.windows.filter { $0.frame.width > 200 && $0.frame.height > 200 &&
                $0.owningApplication?.bundleIdentifier != Bundle.main.bundleIdentifier }
        }
        func remember(_ window: SCWindow) -> Bool {
            guard let owner = window.owningApplication, !owner.bundleIdentifier.isEmpty else { return false }
            let app = NSRunningApplication(processIdentifier: owner.processID)
            let identity = RememberedGame(bundleID: owner.bundleIdentifier, applicationPath: app?.bundleURL?.path, title: window.title)
            if let data = try? JSONEncoder().encode(identity) { UserDefaults.standard.set(data, forKey: key) }
            selectedTargetID = "window:\(window.windowID)"
            return true
        }
        func match(_ identity: RememberedGame, in candidates: [SCWindow]) -> SCWindow? {
            let owned = candidates.filter { $0.owningApplication?.bundleIdentifier == identity.bundleID }
            let exact = owned.filter { $0.title == identity.title }
            if exact.count == 1 { return exact.first }
            return owned.count == 1 ? owned.first : nil
        }
        do {
            var candidates = try await windows()
            if (saved == nil || preferSelection), let selected = candidates.first(where: { "window:\($0.windowID)" == selectedID }) {
                return remember(selected)
            }
            guard let saved else { status = "Select the game window once to remember it for this project."; return false }
            if let window = match(saved, in: candidates) { return remember(window) }
            if candidates.contains(where: { $0.owningApplication?.bundleIdentifier == saved.bundleID }) {
                status = "Multiple game windows found. Select the intended window."; return false
            }
            let running = NSRunningApplication.runningApplications(withBundleIdentifier: saved.bundleID).first
            if let running {
                running.unhide()
                running.activate(options: [])
            } else {
                let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: saved.bundleID)
                    ?? saved.applicationPath.map { URL(fileURLWithPath: $0) }
                guard let url else { status = "Remembered game application could not be located."; return false }
                status = "Launching game…"
                let configuration = NSWorkspace.OpenConfiguration()
                configuration.activates = true
                _ = try await NSWorkspace.shared.openApplication(at: url, configuration: configuration)
            }
            status = "Waiting for game window…"
            for _ in 0..<60 {
                try await Task.sleep(nanoseconds: 500_000_000)
                candidates = try await windows()
                if let window = match(saved, in: candidates) {
                    guard remember(window) else { return false }
                    status = "Game window found. Prepare gameplay, then press Play again."
                    return false
                }
            }
            status = "Game window not found. Open gameplay and select the window if necessary."
        } catch { status = "Could not prepare game: \(error.localizedDescription)" }
        return false
    }

    func refresh() async {
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            targets = content.windows.filter { $0.frame.width > 200 && $0.frame.height > 200 &&
                $0.owningApplication?.bundleIdentifier != Bundle.main.bundleIdentifier }
                .map { CaptureTarget(kind: .window($0.windowID),
                                     name: "\($0.owningApplication?.applicationName ?? "App") — \($0.title ?? "Window")") }
            if !targets.contains(where: { $0.id == selectedTargetID }) {
                selectedTargetID = ""
            }
        } catch { status = "Screen Recording permission required: \(error.localizedDescription)" }
    }

    @Published private(set) var starting = false
    @Published private(set) var stopping = false
    func activateGame() {
        if gamePID != 0 {
            _ = NSRunningApplication(processIdentifier: gamePID)?.activate(options: [])
        }
    }

    func start(activateSelectedGame: Bool = false) async {
        guard !running, !starting, !stopping else { return }
        starting = true
        defer { starting = false }
        status = "Starting playback…"
        speedKmh = nil
        predictedSpeedKmh = nil
        stationarySince = nil; recoveryUntil = 0; lastValidSpeedTime = nil; recoveryOwnsAcceleration = false
        speedStatus = "Waiting for OCR"
        workerError = ""
        guard checkpoint.hasSuffix(".pt"), FileManager.default.fileExists(atPath: checkpoint) else {
            status = "Select an existing .pt checkpoint."; return
        }
        let settings = captureConfiguration
        unlockedPlayback = singleFramePlayback && unlimitedInferenceFPS
        lastPreRollCapture = 0
        lastCapture = 0
        lastKeyTransition.removeAll(); deferredKeyTransitions = 0
        let foreground = NSWorkspace.shared.frontmostApplication
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            let filter: SCContentFilter
            let size: CGSize
            let config = SCStreamConfiguration()
            activeCaptureArea = settings.area
            if settings.area == .window {
                guard let window = content.windows.first(where: { "window:\($0.windowID)" == selectedTargetID }),
                      let owner = window.owningApplication else {
                    status = "Select an available game window."; return
                }
                gamePID = owner.processID
                if activateSelectedGame { activateGame() }
                windowFrame = window.frame
                let scale = NSScreen.screens.map(\.backingScaleFactor).max() ?? 1
                size = CGSize(width: ceil(window.frame.width * scale), height: ceil(window.frame.height * scale))
                filter = SCContentFilter(desktopIndependentWindow: window)
            } else {
                guard let display = content.displays.first(where: { "display:\($0.displayID)" == selectedTargetID }) else {
                    status = "Select an available display."; return
                }
                guard let foreground, foreground.processIdentifier != ProcessInfo.processInfo.processIdentifier else {
                    status = "Focus the game and press F1 to start display playback."; return
                }
                gamePID = foreground.processIdentifier
                filter = SCContentFilter(display: display, excludingWindows: [])
                let fullSize = CGSize(width: display.width, height: display.height)
                let rect = settings.area == .center ? settings.centerCrop(for: fullSize) : CGRect(origin: .zero, size: fullSize)
                if settings.area == .center { config.sourceRect = rect }
                size = rect.size
                let sx = display.frame.width / max(1, fullSize.width)
                let sy = display.frame.height / max(1, fullSize.height)
                windowFrame = CGRect(x: display.frame.minX + rect.minX * sx, y: display.frame.minY + rect.minY * sy, width: rect.width * sx, height: rect.height * sy)
            }
            let outputSize = settings.outputDimensions(for: size)
            config.width = max(1, Int(outputSize.width))
            config.height = max(1, Int(outputSize.height))
            config.minimumFrameInterval = CMTime(seconds: 1.0 / (unlockedPlayback ? maximumInferenceFPS : min(maximumInferenceFPS, max(0.1, settings.framesPerSecond))), preferredTimescale: 60000)
            config.pixelFormat = kCVPixelFormatType_32BGRA
            config.showsCursor = false
            config.capturesAudio = false
            let executable = URL(fileURLWithPath: python)
            let worker = Process()
            worker.executableURL = executable.path.hasPrefix("/") ? executable :
                URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent(python)
            worker.arguments = ["training/play.py", "--checkpoint", checkpoint, "--key-threshold", String(keyConfidenceThreshold)]
            worker.arguments?.append(contentsOf: ["--speed-limit", "0", "--recovery-wait", "0", "--recovery-pulse", String(recoveryPulse)])
            let simultaneous = UserDefaults.standard.object(forKey: "GameAINet.simple.simultaneous") as? Bool ?? true
            let includeNone = UserDefaults.standard.object(forKey: "GameAINet.simple.includeNone") as? Bool ?? true
            if !simultaneous {
                worker.arguments?.append("--exclusive-keys")
                if !includeNone { worker.arguments?.append("--force-key") }
            }
            UserDefaults.standard.set(keyConfidenceThreshold, forKey: "GameAINet.play.keyConfidenceThreshold")
            worker.currentDirectoryURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            let toWorker = Pipe(), fromWorker = Pipe()
            worker.standardInput = toWorker
            worker.standardOutput = fromWorker
            let errors = Pipe()
            worker.standardError = errors
            errors.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let bytes = handle.availableData
                guard !bytes.isEmpty else { return }
                let message = String(decoding: bytes, as: UTF8.self)
                Task { @MainActor in self?.workerError = String(message.suffix(600)) }
            }
            try worker.run()
            process = worker
            input = toWorker.fileHandleForWriting
            output = fromWorker.fileHandleForReading
            pending = Data()
            waitingForPrediction = false
            workerReady = false
            predictions = 0
            inactivePredictionFrames = 2; dynamicThreshold = keyConfidenceThreshold; predictionThreshold = keyConfidenceThreshold; modelKeys = []; keyProbabilities = [:]; keyThresholds = [:]; desiredKeys = []; noKeyProbability = nil; manualTestStatus = ""
            latestLatencyMs = 0
            meanLatencyMs = 0
            maxLatencyMs = 0
            p95LatencyMs = 0
            actualInferenceFPS = 0
            latencySumMs = 0
            latencyCount = 0
            latencyHistogram.removeAll()
            throughputTimes.removeAll()
            lastPerformanceRefresh = 0
            lastRequestTime = 0
            previousPredictionSignature = nil
            unchangedSince = 0
            lastRecoveryTime = 0
            recoveryActions = 0
            stuckStatus = "Waiting for predictions"
            capturedFrames = 0
            visualPreRoll.removeAll()
            executedActions = 0
            suppressedActions = 0
            cancelledActions = 0
            duplicateActions = 0
            plannedActions = []
            mouseSamples = []
            mousePredictionStatus = "Waiting for model"
            lastExecuted = "None"
            lastPredictionTime = 0
            workerError = ""
            inferenceState = "Loading model"
            generation += 1
            let token = generation
            fromWorker.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let bytes = handle.availableData
                guard !bytes.isEmpty else { return }
                Task { @MainActor in self?.consume(bytes, token: token) }
            }
            let capture = SCStream(filter: filter, configuration: config, delegate: self)
            try capture.addStreamOutput(self, type: .screen, sampleHandlerQueue: DispatchQueue(label: "gameainet.play.capture"))
            stream = capture
            try await capture.startCapture()
            guard generation == token, !stopping else {
                try? await capture.stopCapture()
                return
            }
            running = true
            humanTakeover = false
            if automaticHumanOverride { installTakeoverMonitor() }
            startedAt = ProcessInfo.processInfo.systemUptime
            status = "Running — press Stop to release all inputs."
            playControlCue("Glass")
            monitorTask?.cancel()
            monitorTask = Task { @MainActor [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 300_000_000)
                    guard let self, self.running else { break }
                    self.updateDiagnostics()
                }
            }
        } catch {
            let message = "Cannot start: \(error.localizedDescription)"
            await stop()
            status = message
        }
    }

    func stop() async {
        guard !stopping else { return }
        let wasRunning = running
        stopping = true
        manualTestTask?.cancel()
        manualTestTask = nil
        defer { stopping = false }
        finishCorrection()
        humanTakeover = false
        removeTakeoverMonitor()
        generation += 1
        running = false
        scheduled?.cancel()
        scheduled = nil
        scheduledPendingCount = 0
        monitorTask?.cancel()
        monitorTask = nil
        releaseAll()
        plannedActions = []
        previousPredictionSignature = nil
        stuckStatus = "Stopped"
        inferenceState = "Stopped"
        focusState = "Not running"
        waitingForPrediction = false
        let oldStream = stream
        stream = nil
        if let oldStream { try? await oldStream.stopCapture() }
        output?.readabilityHandler = nil
        input?.closeFile()
        input = nil
        output = nil
        if let process, process.isRunning { process.terminate() }
        process = nil
        if let frameURL { try? FileManager.default.removeItem(at: frameURL) }
        frameURL = nil
        // Preserve the last captured context until the next play session starts.
        status = "Stopped. All AI-held inputs released."
        if wasRunning { playControlCue("Pop") }
    }

    nonisolated func stream(_ stream: SCStream, didStopWithError error: Error) {
        Task { @MainActor in
            guard self.stream === stream, !self.stopping else { return }
            await self.stop()
            self.status = "Capture stopped: \(error.localizedDescription)"
        }
    }

    nonisolated func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sampleBuffer.isValid,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        Task { @MainActor in self.capture(pixelBuffer) }
    }

    func captureSpeedometerScreenshot(targetID: String, settings: RecorderConfiguration) async throws -> Data {
        if running, let frameURL, let data = try? Data(contentsOf: frameURL) { return data }
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        let filter: SCContentFilter
        let config = SCStreamConfiguration()
        let size: CGSize
        if settings.area == .window, let window = content.windows.first(where: { "window:\($0.windowID)" == targetID }) {
            filter = SCContentFilter(desktopIndependentWindow: window)
            let scale = NSScreen.screens.map(\.backingScaleFactor).max() ?? 1
            size = CGSize(width: ceil(window.frame.width * scale), height: ceil(window.frame.height * scale))
        } else if settings.area != .window, let display = content.displays.first(where: { "display:\($0.displayID)" == targetID }) {
            filter = SCContentFilter(display: display, excludingWindows: [])
            let full = CGSize(width: display.width, height: display.height)
            let rect = settings.area == .center ? settings.centerCrop(for: full) : CGRect(origin: .zero, size: full)
            if settings.area == .center { config.sourceRect = rect }
            size = rect.size
        } else {
            throw NSError(domain: "GameAINet", code: 1, userInfo: [NSLocalizedDescriptionKey: "Select an available capture source first."])
        }
        let output = settings.outputDimensions(for: size)
        config.width = max(1, Int(output.width)); config.height = max(1, Int(output.height))
        config.showsCursor = false
        let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        guard let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]) else {
            throw NSError(domain: "GameAINet", code: 2, userInfo: [NSLocalizedDescriptionKey: "Could not encode screenshot."])
        }
        return data
    }

    private func capture(_ buffer: CVPixelBuffer) {
        guard running else { return }
        if humanTakeover {
            saveCorrectionFrame(buffer)
            return
        }
        guard workerReady, !waitingForPrediction, process?.isRunning == true else { return }
        let now = ProcessInfo.processInfo.systemUptime
        guard now-lastCapture >= 1.0 / (unlockedPlayback ? maximumInferenceFPS : min(maximumInferenceFPS, max(0.1, captureConfiguration.framesPerSecond))) else { return }
        lastCapture = now
        capturedFrames += 1
        waitingForPrediction = true
        lastRequestTime = now
        inferenceState = "Waiting for model"
        do {
            let image = CIImage(cvPixelBuffer: buffer)
            guard let cg = imageContext.createCGImage(image, from: image.extent),
                  let data = NSBitmapImageRep(cgImage: cg).representation(using: .jpeg, properties: [.compressionFactor: 0.75]) else {
                waitingForPrediction = false; return
            }
            if now-lastPreRollCapture >= 1.0 / max(0.1, captureConfiguration.framesPerSecond),
               let contextImage = imageContext.createCGImage(
                   CIImage(cgImage: cg).transformed(by: CGAffineTransform(
                       scaleX: 960.0 / CGFloat(cg.width), y: 540.0 / CGFloat(cg.height))),
                   from: CGRect(x: 0, y: 0, width: 960, height: 540)),
               let resized = NSBitmapImageRep(cgImage: contextImage).representation(using: .jpeg,
                   properties: [.compressionFactor: 0.75]) {
                lastPreRollCapture = now
                visualPreRoll.append((time: now, jpeg: resized))
            }
            visualPreRoll.removeAll { now - $0.time > visualPreRollSeconds }
            if visualPreRoll.count > visualPreRollMaximumFrames {
                visualPreRoll.removeFirst(visualPreRoll.count - visualPreRollMaximumFrames)
            }
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("gameainet-play-\(UUID().uuidString).jpg")
            try data.write(to: url)
            if let previous = frameURL { try? FileManager.default.removeItem(at: previous) }
            frameURL = url
            let mouse = CGEvent(source: nil)?.location ?? .zero
            let x = (mouse.x-windowFrame.minX)/max(1,windowFrame.width)
            let y = (mouse.y-windowFrame.minY)/max(1,windowFrame.height)
            let request: [String: Any] = [
                "speed_session": speedSession?.path ?? "",
                "image": url.path, "held_keys": Array(heldKeys), "held_buttons": Array(heldButtons),
                "cursor": [x,y],
                "mouse_history": mouseHistory.suffix(20).map { ["dx": $0.dx, "dy": $0.dy, "age": max(0,now-$0.time)] },
                "history": history.suffix(20).map {
                    ["code": $0.code, "down": $0.down, "age": max(0,now-$0.time)] as [String: Any]
                }
            ]
            let payload = try JSONSerialization.data(withJSONObject: request)
            input?.write(payload + Data([10]))
        } catch {
            waitingForPrediction = false
            status = "Capture/inference error: \(error.localizedDescription)"
        }
    }

    /// Export the captured context before takeover. Times are monotonic system uptime.
    func exportVisualPreRoll(to directory: URL) throws -> [(time: TimeInterval, file: String)] {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var result: [(time: TimeInterval, file: String)] = []
        for (index, frame) in visualPreRoll.enumerated() {
            let filename = String(format: "%06d.jpg", index)
            try frame.jpeg.write(to: directory.appendingPathComponent(filename))
            result.append((time: frame.time, file: filename))
        }
        return result
    }

    private func consume(_ data: Data, token: Int) {
        guard token == generation else { return }
        pending.append(data)
        while let end = pending.firstIndex(of: 10) {
            let line = Data(pending.prefix(upTo: end))
            pending.removeSubrange(...end)
            guard let response = try? JSONDecoder().decode(PlayResponse.self, from: line) else {
                workerError = String(String(decoding: line, as: UTF8.self).suffix(600))
                if let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any], object["kind"] as? String == "prediction" {
                    waitingForPrediction = false
                    status = "Invalid prediction response: " + workerError
                    inferenceState = "Prediction decoding failed"
                }
                continue
            }
            if response.kind == "ready" {
                workerReady = true
                modelKeys = response.keys ?? []
                mouseMode = response.mouse_mode ?? "cursor"
                if mouseMode == "disabled" { mousePredictionStatus = "Mouse control disabled" }
                inferenceState = "Model ready"
            } else if response.kind == "prediction", let actions = response.actions {
                waitingForPrediction = false
                if humanTakeover { continue }
                predictions += 1
                keyProbabilities = response.key_probabilities ?? [:]
                keyThresholds = response.key_thresholds ?? [:]
                desiredKeys = response.desired_keys ?? []
                noKeyProbability = response.no_key_probability
                if manualTestTask != nil { continue }
                speedKmh = response.speed_kmh
                predictedSpeedKmh = response.predicted_speed_kmh
                speedStatus = response.speed_status ?? "OCR not reported by this model"
                lastPredictionTime = ProcessInfo.processInfo.systemUptime
                recordPerformance(at: lastPredictionTime)
                predictionAge = "Just now"
                // A single key/button cannot transition both ways at the same timestamp.
                // Keep the last prediction for each control at that timestamp.
                let actions = Self.resolveSimultaneousControlTransitions(drivingAssistance(adaptiveActions(actions.filter { mouseMode != "disabled" || $0.kind == "key" })))
                var finalKeys = heldKeys
                for action in actions.sorted(by: { $0.delay < $1.delay }) where action.kind == "key" {
                    if let code = action.code, let down = action.down {
                        if down { finalKeys.insert(code) } else { finalKeys.remove(code) }
                    }
                }
                desiredKeys = finalKeys.sorted()
                plannedActions = actions
                let signature = predictionSignature(actions)
                if signature != previousPredictionSignature {
                    previousPredictionSignature = signature
                    unchangedSince = lastPredictionTime
                    stuckStatus = "Predictions changing"
                }
                if let probability = response.mouse_probability, let delay = response.mouse_raw_delay {
                    mousePredictionStatus = String(format: "First movement probability %.1f%% · raw delay %.2f s · decoded movements %d", probability * 100, delay, response.mouse_count ?? 0)
                }
                if scheduled != nil { cancelledActions += scheduledPendingCount }
                scheduled?.cancel()
                scheduledPendingCount = actions.count
                let sequence = generation
                let ordered = actions.sorted { $0.delay < $1.delay }
                if unlockedPlayback && ordered.allSatisfy({ $0.delay <= 0 }) {
                    for action in ordered { execute(action) }
                    scheduledPendingCount = 0
                    scheduled = nil
                    continue
                }
                scheduled = Task { @MainActor [weak self] in
                    let origin = ProcessInfo.processInfo.systemUptime
                    for action in ordered {
                        guard let self, self.running, self.generation == sequence, !Task.isCancelled else { return }
                        let wait = origin + max(0,action.delay) - ProcessInfo.processInfo.systemUptime
                        if wait > 0 { try? await Task.sleep(nanoseconds: UInt64(wait*1_000_000_000)) }
                        guard self.running, self.generation == sequence, !Task.isCancelled else { return }
                        self.scheduledPendingCount = max(0, self.scheduledPendingCount - 1)
                        self.execute(action)
                    }
                }
            } else if response.kind == "error" {
                waitingForPrediction = false
                status = response.message ?? "Inference error"
                workerError = status
                inferenceState = "Model error"
            }
        }
    }

    private func drivingAssistance(_ actions: [PlayAction]) -> [PlayAction] {
        let now = ProcessInfo.processInfo.systemUptime
        var result = actions
        func transition(_ code: Int, _ down: Bool) -> PlayAction {
            PlayAction(kind: "key", confidence: 1, code: code, down: down, delay: 0, dx: nil, dy: nil)
        }
        let valid = speedKmh.map { $0.isFinite && $0 >= 0 } ?? false
        guard valid else {
            stationarySince = nil; recoveryUntil = 0; lastValidSpeedTime = nil; recoveryOwnsAcceleration = false
            speedStatus = "Speed unknown — driving assistance inactive"
            return actions
        }
        if now - (lastValidSpeedTime ?? now) > 2 { stationarySince = nil; recoveryUntil = 0 }
        lastValidSpeedTime = valid ? now : nil
        if recoveryEnabled, valid, let speed = speedKmh, speed <= 0.5 {
            if stationarySince == nil { stationarySince = now }
            if now >= recoveryUntil, now - (stationarySince ?? now) >= recoveryWait {
                recoveryUntil = now + recoveryPulse; stationarySince = recoveryUntil
            }
        } else { stationarySince = nil; recoveryUntil = 0 }
        let limited = speedLimiterEnabled && valid && (speedKmh ?? 0) >= speedLimit
        if limited { recoveryUntil = 0 }
        if limited {
            result.removeAll { $0.kind == "key" && $0.code == accelerationKey && $0.down == true }
            if heldKeys.contains(accelerationKey) { result.append(transition(accelerationKey, false)) }
            recoveryOwnsAcceleration = false
        }
        if now >= recoveryUntil { recoveryOwnsAcceleration = false }
        if limited { speedStatus = "Limiter active: acceleration blocked" }
        else if valid && now < recoveryUntil && modelKeys.contains(accelerationKey) {
            result.removeAll { $0.kind == "key" && ($0.code == accelerationKey || $0.code == brakeKey) }
            if heldKeys.contains(brakeKey) { result.append(transition(brakeKey, false)) }
            if !heldKeys.contains(accelerationKey) { result.append(transition(accelerationKey, true)); recoveryOwnsAcceleration = true }
            speedStatus = "Recovery pulse active"
        }
        return result
    }

    private static func resolveSimultaneousControlTransitions(_ actions: [PlayAction]) -> [PlayAction] {
        // Only collapse conflicting transitions of the same physical control.
        // Different keys, mouse buttons, and movements remain independent.
        var lastTransition: [String: Int] = [:]
        for (index, action) in actions.enumerated() {
            guard (action.kind == "key" || action.kind == "button"),
                  let code = action.code, action.down != nil else { continue }
            let timestamp = max(0, action.delay)
            let identity = "\(action.kind):\(code):\(timestamp)"
            lastTransition[identity] = index
        }
        return actions.enumerated().compactMap { index, action in
            guard (action.kind == "key" || action.kind == "button"),
                  let code = action.code, action.down != nil else { return action }
            let identity = "\(action.kind):\(code):\(max(0, action.delay))"
            return lastTransition[identity] == index ? action : nil
        }
    }

    // Ignore predicted delays and insignificant numeric jitter when detecting repeated actions.
    private func predictionSignature(_ actions: [PlayAction]) -> String {
        actions.prefix(5).map { action in
            if action.kind == "move" {
                let x = Int(((action.dx ?? 0) * 100).rounded())
                let y = Int(((action.dy ?? 0) * 100).rounded())
                return "move:\(x):\(y)"
            }
            return "\(action.kind):\(action.code ?? -1):\(action.down == true)"
        }.joined(separator: "|")
    }

    // Retain the player for the entire asynchronous playback.
    private var controlCuePlayer: AVAudioPlayer?

    private func playControlCue(_ name: String) {
        let notes: [Double]
        switch name {
        case "Glass": notes = [660, 880, 1100]
        case "Pop": notes = [1100, 880, 660]
        default: notes = [880, 440, 880, 440]
        }
        let rate = 44100
        let noteSamples = rate * 22 / 100
        let gapSamples = rate * 4 / 100
        var pcm = Data()
        for frequency in notes {
            for i in 0..<noteSamples {
                let t = Double(i) / Double(rate)
                let envelope = min(1.0, Double(i) / 220.0, Double(noteSamples - i) / 440.0)
                let wave = 0.8 * sin(2 * Double.pi * frequency * t)
                    + 0.2 * sin(4 * Double.pi * frequency * t)
                var sample = Int16(wave * envelope * 30000).littleEndian
                withUnsafeBytes(of: &sample) { pcm.append(contentsOf: $0) }
            }
            pcm.append(Data(count: gapSamples * 2))
        }
        var wav = Data()
        func ascii(_ value: String) { wav.append(contentsOf: value.utf8) }
        func u32(_ value: UInt32) {
            var v = value.littleEndian
            withUnsafeBytes(of: &v) { wav.append(contentsOf: $0) }
        }
        func u16(_ value: UInt16) {
            var v = value.littleEndian
            withUnsafeBytes(of: &v) { wav.append(contentsOf: $0) }
        }
        ascii("RIFF"); u32(UInt32(36 + pcm.count)); ascii("WAVE")
        ascii("fmt "); u32(16); u16(1); u16(1)
        u32(UInt32(rate)); u32(UInt32(rate * 2)); u16(2); u16(16)
        ascii("data"); u32(UInt32(pcm.count)); wav.append(pcm)
        do {
            controlCuePlayer?.stop()
            let player = try AVAudioPlayer(data: wav)
            controlCuePlayer = player
            player.volume = 1.0
            player.prepareToPlay()
            if !player.play() {
                NSLog("GameAINet: recording cue playback failed: %@", name)
                NSSound.beep()
            }
        } catch {
            NSLog("GameAINet: recording cue error: %@", error.localizedDescription)
            NSSound.beep()
        }
    }

    private func execute(_ action: PlayAction) {
        guard running, !humanTakeover else { return }
        guard mouseMode != "disabled" || action.kind == "key" else { return }
        if gamePID != 0 && NSWorkspace.shared.frontmostApplication?.processIdentifier != gamePID {
            suppressedActions += 1
            focusState = "Game not focused — input blocked"
            return
        }
        let previousExecuted = executedActions
        defer {
            if executedActions > previousExecuted && action.down != false && dynamicThresholdEnabled {
                inactivePredictionFrames = 0
                dynamicThreshold = min(1, keyConfidenceThreshold + 0.10)
            }
        }
        let source = CGEventSource(stateID: .hidSystemState)
        if action.kind == "key", let code = action.code, (0...127).contains(code), let down = action.down {
            if down == heldKeys.contains(code) { duplicateActions += 1; return }
            let now = ProcessInfo.processInfo.systemUptime
            let safetyRelease = !down && code == accelerationKey && speedLimiterEnabled && (speedKmh.map { $0.isFinite && $0 >= speedLimit } ?? false)
            if singleFramePlayback && manualTestTask == nil && !safetyRelease,
               let previous = lastKeyTransition[code], now - previous < minimumKeyStateDuration {
                deferredKeyTransitions += 1
                return
            }
            if let event = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(code), keyDown: down) {
                event.setIntegerValueField(.eventSourceUserData, value: InputMonitor.aiEventMarker)
                event.post(tap: .cghidEventTap)
                executedActions += 1
                lastKeyTransition[code] = now
                lastExecuted = "Key \(code) \(down ? "down" : "up")"
                if down { heldKeys.insert(code); heldKeyConfidence[code] = action.confidence }
                else { heldKeys.remove(code); heldKeyConfidence.removeValue(forKey: code) }
                activeKeys = heldKeys.sorted()
                history.append(("k\(code)",down,ProcessInfo.processInfo.systemUptime))
            }
        } else if action.kind == "button", let code = action.code, (0...2).contains(code), let down = action.down {
            if down == heldButtons.contains(code) { duplicateActions += 1; return }
            let button = CGMouseButton(rawValue: UInt32(code)) ?? .left
            let type: CGEventType = code == 0 ? (down ? .leftMouseDown : .leftMouseUp) :
                code == 1 ? (down ? .rightMouseDown : .rightMouseUp) : (down ? .otherMouseDown : .otherMouseUp)
            if let event = CGEvent(mouseEventSource: source, mouseType: type,
                                   mouseCursorPosition: CGEvent(source: nil)?.location ?? .zero, mouseButton: button) {
                event.post(tap: .cghidEventTap)
                executedActions += 1
                lastExecuted = "Mouse button \(code) \(down ? "down" : "up")"
                if down { heldButtons.insert(code); heldButtonConfidence[code] = action.confidence }
                else { heldButtons.remove(code); heldButtonConfidence.removeValue(forKey: code) }
                activeButtons = heldButtons.sorted()
                history.append(("b\(code)",down,ProcessInfo.processInfo.systemUptime))
            }
        } else if action.kind == "move" {
            let location = CGEvent(source: source)?.location ?? .zero
            let dx = CGFloat(max(-1,min(1,action.dx ?? 0)))*windowFrame.width
            let dy = CGFloat(max(-1,min(1,action.dy ?? 0)))*windowFrame.height
            let point = CGPoint(x: location.x+dx,y: location.y+dy)
            if let event = CGEvent(mouseEventSource: source, mouseType: .mouseMoved,
                                   mouseCursorPosition: point, mouseButton: .left) {
                event.setIntegerValueField(.eventSourceUserData, value: InputMonitor.aiEventMarker)
                event.post(tap: .cghidEventTap)
            }
            executedActions += 1
            lastExecuted = String(format: "Mouse dx %.3f dy %.3f", Double(dx/max(1,windowFrame.width)), Double(dy/max(1,windowFrame.height)))
            mouseHistory.append((dx: Double(dx/max(1,windowFrame.width)),
                                 dy: Double(dy/max(1,windowFrame.height)),
                                 time: ProcessInfo.processInfo.systemUptime))
            if mouseHistory.count > 200 { mouseHistory.removeFirst(mouseHistory.count-200) }
            mouseSampleID += 1
            let sampleTime = ProcessInfo.processInfo.systemUptime
            mouseSamples.append(PlayMouseSample(timestamp: sampleTime, id: mouseSampleID,
                dx: Double(dx/max(1,windowFrame.width)), dy: Double(dy/max(1,windowFrame.height))))
            mouseSamples.removeAll { sampleTime - $0.timestamp >= 15 }
        }
        if history.count > 200 { history.removeFirst(history.count-200) }
    }

    private func releaseAll() {
        let source = CGEventSource(stateID: .hidSystemState)
        for key in heldKeys {
            if let event = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(key), keyDown: false) {
                event.setIntegerValueField(.eventSourceUserData, value: InputMonitor.aiEventMarker)
                event.post(tap: .cghidEventTap)
            }
        }
        for code in heldButtons {
            let button = CGMouseButton(rawValue: UInt32(code)) ?? .left
            let type: CGEventType = code == 0 ? .leftMouseUp : code == 1 ? .rightMouseUp : .otherMouseUp
            if let event = CGEvent(mouseEventSource: source, mouseType: type,
                                   mouseCursorPosition: CGEvent(source: source)?.location ?? .zero,
                                   mouseButton: button) {
                event.setIntegerValueField(.eventSourceUserData, value: InputMonitor.aiEventMarker)
                event.post(tap: .cghidEventTap)
            }
        }
        heldKeys.removeAll()
        lastKeyTransition.removeAll()
        heldButtons.removeAll()
        activeKeys = []
        activeButtons = []
        heldKeyConfidence = [:]
        heldButtonConfidence = [:]
        history.removeAll()
        mouseHistory.removeAll()
    }
    // Listen-only event tap: hardware input interrupts AI, while tagged synthetic
    // events and global F1/F12 controls never trigger takeover.
    private func installTakeoverMonitor() {
        removeTakeoverMonitor()
        let types: [CGEventType] = [.keyDown, .leftMouseDown, .rightMouseDown,
            .otherMouseDown, .mouseMoved, .leftMouseDragged, .rightMouseDragged, .otherMouseDragged]
        let mask = types.reduce(CGEventMask(0)) { $0 | (CGEventMask(1) << $1.rawValue) }
        let context = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap,
            options: .listenOnly, eventsOfInterest: mask, callback: { _, type, event, context in
                guard let context else { return Unmanaged.passUnretained(event) }
                let controller = Unmanaged<PlayController>.fromOpaque(context).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    Task { @MainActor in
                        if let tap = controller.takeoverTap { CGEvent.tapEnable(tap: tap, enable: true) }
                    }
                } else if event.getIntegerValueField(.eventSourceUserData) != InputMonitor.aiEventMarker {
                    let key = event.getIntegerValueField(.keyboardEventKeycode)
                    let isShortcut = type == .keyDown && (key == 111 || key == 122 || key == 10)
                    let repeated = type == .keyDown && event.getIntegerValueField(.keyboardEventAutorepeat) != 0
                    let mouse = type == .mouseMoved || type == .leftMouseDragged ||
                        type == .rightMouseDragged || type == .otherMouseDragged
                    let significantMouse = abs(event.getIntegerValueField(.mouseEventDeltaX)) +
                        abs(event.getIntegerValueField(.mouseEventDeltaY)) >= 3
                    if !isShortcut && !repeated && (!mouse || significantMouse) {
                        Task { @MainActor in controller.beginHumanTakeover() }
                    }
                }
                return Unmanaged.passUnretained(event)
            }, userInfo: context) else {
            status = "Input Monitoring permission required for automatic takeover."
            return
        }
        takeoverTap = tap
        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        takeoverSource = source
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
    }

    private func removeTakeoverMonitor() {
        if let source = takeoverSource { CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes) }
        if let tap = takeoverTap { CGEvent.tapEnable(tap: tap, enable: false) }
        takeoverSource = nil
        takeoverTap = nil
    }

    private func beginHumanTakeover() {
        guard automaticHumanOverride, running, !humanTakeover,
              gamePID == 0 || NSWorkspace.shared.frontmostApplication?.processIdentifier == gamePID else { return }
        humanTakeover = true
        scheduled?.cancel()
        scheduled = nil
        plannedActions = []
        releaseAll()
        waitingForPrediction = false
        do {
            guard let destination = correctionDestination else {
                status = "Human control active; configure a recording project to save corrections."
                return
            }
            let name = "session_correction_\(ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-"))_\(UUID().uuidString.prefix(6))"
            let session = destination.appendingPathComponent(name, isDirectory: true)
            let frameDir = session.appendingPathComponent("frames", isDirectory: true)
            try FileManager.default.createDirectory(at: frameDir, withIntermediateDirectories: true)
            if let speedSession {
                let source = speedSession.appendingPathComponent("speed_region.json")
                if FileManager.default.fileExists(atPath: source.path) {
                    try FileManager.default.copyItem(at: source, to: session.appendingPathComponent("speed_region.json"))
                }
            }
            let buffered = visualPreRoll
            let startTime = buffered.first?.time ?? ProcessInfo.processInfo.systemUptime
            let takeoverTime = ProcessInfo.processInfo.systemUptime
            let metadata: [String: Any] = [
                "format_version": 2, "log_format": "csv", "resize_mode": "stretch",
                "clock": "process_system_uptime", "started_at_utc": ISO8601DateFormatter().string(from: Date()),
                "capture_target": "AI takeover: selected game window",
                "capture_area": activeCaptureArea.rawValue,
                "capture_requested_width": Int(windowFrame.width), "capture_requested_height": Int(windowFrame.height),
                "output_width": 960, "output_height": 540, "fps": captureConfiguration.framesPerSecond,
                "image_format": "jpg", "audio": ["enabled": false],
                "recording_configuration": ["keyboard": true, "mouse_movement": true, "mouse_buttons": true, "scroll": true],
                "correction": ["takeover_at_seconds": takeoverTime-startTime,
                               "context_only_until_seconds": takeoverTime-startTime,
                               "recurrent_state_at_takeover": "zero"]
            ]
            try JSONSerialization.data(withJSONObject: metadata, options: [.prettyPrinted, .sortedKeys])
                .write(to: session.appendingPathComponent("metadata.json"), options: .atomic)
            let eventLog = try EventLog(url: session.appendingPathComponent("events.csv"),
                                        startedAt: startTime, columns: EventLog.eventColumns)
            let frameLog = try EventLog(url: session.appendingPathComponent("frames.csv"),
                                        startedAt: startTime, columns: EventLog.frameColumns)
            for (index, frame) in buffered.enumerated() {
                let filename = String(format: "%06d.jpg", index)
                try frame.jpeg.write(to: frameDir.appendingPathComponent(filename))
                frameLog.append(["index": .number(Double(index)), "file": .string("frames/" + filename),
                                 "width": .number(960), "height": .number(540)], at: frame.time)
            }
            var config = RecorderConfiguration()
            config.area = .window
            config.captureGameAudio = false
            let monitor = InputMonitor(log: eventLog, configuration: config,
                                       origin: windowFrame.origin, captureSize: windowFrame.size,
                                       metrics: RecordingMetrics())
            do { try monitor.start() } catch {
                eventLog.close(); frameLog.close()
                throw error
            }
            correctionEvents = eventLog
            correctionFrames = frameLog
            correctionMonitor = monitor
            correctionFrameDirectory = frameDir
            correctionSessionURL = session
            correctionStart = startTime
            correctionIndex = buffered.count
            correctionLastFrame = 0
            status = "Human takeover — recording correction. Press F1 to resume AI."
        } catch {
            status = "Human takeover active, but recording failed: \(error.localizedDescription)"
        }
    }

    private func saveCorrectionFrame(_ buffer: CVPixelBuffer) {
        guard let directory = correctionFrameDirectory, let log = correctionFrames else { return }
        let now = ProcessInfo.processInfo.systemUptime
        guard now - correctionLastFrame >= 1.0 / max(0.1, captureConfiguration.framesPerSecond) else { return }
        correctionLastFrame = now
        let image = CIImage(cvPixelBuffer: buffer)
        let size = CGSize(width: 960, height: 540)
        let scaled = image.transformed(by: CGAffineTransform(translationX: -image.extent.minX, y: -image.extent.minY))
            .transformed(by: CGAffineTransform(scaleX: size.width / image.extent.width,
                                                              y: size.height / image.extent.height))
        let filename = String(format: "%06d.jpg", correctionIndex)
        let url = directory.appendingPathComponent(filename)
        do {
            try imageContext.writeJPEGRepresentation(of: scaled, to: url,
                colorSpace: CGColorSpaceCreateDeviceRGB(),
                options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.75])
            let held = correctionMonitor?.heldState() ?? (keys: [Int](), buttons: [Int]())
            log.append(["index": .number(Double(correctionIndex)), "file": .string("frames/" + filename),
                        "width": .number(960), "height": .number(540),
                        "held_keys": .string(held.keys.map(String.init).joined(separator: ";")),
                        "held_mouse_buttons": .string(held.buttons.map(String.init).joined(separator: ";"))], at: now)
            correctionIndex += 1
        } catch {
            status = "Correction frame write failed: \(error.localizedDescription)"
        }
    }

    private func finishCorrection() {
        correctionMonitor?.stop()
        correctionMonitor = nil
        correctionEvents?.close()
        correctionFrames?.close()
        correctionEvents = nil
        correctionFrames = nil
        correctionFrameDirectory = nil
    }

    func resumeAfterTakeover() {
        guard running, humanTakeover else { return }
        finishCorrection()
        // The inference worker retains its visual deque but starts a fresh recurrent state.
        let reset: [String: Any] = ["kind": "reset", "preserve_visual_history": true]
        if let data = try? JSONSerialization.data(withJSONObject: reset) {
            input?.write(data + Data([10]))
        }
        history.removeAll()
        mouseHistory.removeAll()
        humanTakeover = false
        waitingForPrediction = false
        lastCapture = 0
        status = "AI resumed with reset recurrent state and retained visual context."
    }

    private func updateDiagnostics() {
        refreshThroughput(at: ProcessInfo.processInfo.systemUptime)
        let now = ProcessInfo.processInfo.systemUptime
        let focused = gamePID == 0 || NSWorkspace.shared.frontmostApplication?.processIdentifier == gamePID
        focusState = focused ? "Game focused" : "Game not focused — input blocked"
        if lastPredictionTime > 0 {
            predictionAge = String(format: "%.1f s ago", now-lastPredictionTime)
        }
        if !humanTakeover && predictions > 0 && unchangedSince > 0 {
            let duration = now-unchangedSince
            stuckStatus = String(format: "Same predictions for %.1f s · %d recovery movements", duration, recoveryActions)
            // Do not inject when the game is unfocused or inference has stopped.
            // Limit recovery to one small cursor movement every two seconds.
            if mouseMode != "disabled" && duration >= 2.0 && now-lastRecoveryTime >= 2.0 &&
                now-lastPredictionTime < 1.0 && process?.isRunning == true && focused {
                lastRecoveryTime = now
                let direction = Bool.random() ? 1.0 : -1.0
                let horizontal = Bool.random()
                let action = PlayAction(kind: "move", confidence: nil, code: nil, down: nil, delay: 0,
                    dx: horizontal ? direction * 0.003 : 0,
                    dy: horizontal ? 0 : direction * 0.003)
                execute(action)
                recoveryActions += 1
            }
        }
        if process?.isRunning != true {
            waitingForPrediction = false
            workerReady = false
            inferenceState = "Python worker exited" + (workerError.isEmpty ? "" : " — " + workerError)
        } else if !workerReady {
            inferenceState = "Loading model" + (workerError.isEmpty ? "" : " — " + workerError)
        } else if waitingForPrediction {
            let age = now-lastRequestTime
            if age > 5 {
                inferenceState = String(format: "Model stalled (%.1f s)", age)
                if !workerError.isEmpty { inferenceState += " — " + workerError }
            } else {
                inferenceState = String(format: "Inference in progress (%.1f s)", age)
            }
        } else if process?.isRunning != true {
            inferenceState = "Python worker exited"
            if !workerError.isEmpty { inferenceState += " — " + workerError }
        } else {
            inferenceState = "Ready for next frame"
        }
    }

}
