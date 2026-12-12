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
}

struct PlayMouseSample: Identifiable {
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
    @Published var predictions = 0
    @Published var capturedFrames = 0
    @Published var executedActions = 0
    @Published var suppressedActions = 0
    @Published var cancelledActions = 0
    @Published var duplicateActions = 0
    @Published var plannedActions: [PlayAction] = []
    @Published var activeKeys: [Int] = []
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
    private var windowID: CGWindowID = 0
    private var gamePID: pid_t = 0
    private var startedAt: TimeInterval = 0
    private var windowFrame = CGRect.zero
    private var mouseMode = "cursor"
    private var lastCapture: TimeInterval = 0
    private let imageContext = CIContext()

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

    func start() async {
        guard !running else { return }
        guard checkpoint.hasSuffix(".pt"), FileManager.default.fileExists(atPath: checkpoint) else {
            status = "Select an existing .pt checkpoint."; return
        }
        guard case .window(let id)? = targets.first(where: { $0.id == selectedTargetID })?.kind else {
            status = "Select a game window."; return
        }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            guard let window = content.windows.first(where: { $0.windowID == id }) else {
                status = "Game window is no longer available."; return
            }
            windowID = id
            gamePID = window.owningApplication?.processID ?? 0
            windowFrame = window.frame
            let filter = SCContentFilter(desktopIndependentWindow: window)
            let config = SCStreamConfiguration()
            config.width = max(1, Int(window.frame.width))
            config.height = max(1, Int(window.frame.height))
            config.minimumFrameInterval = CMTime(value: 1, timescale: 5)
            config.pixelFormat = kCVPixelFormatType_32BGRA
            config.showsCursor = true
            config.capturesAudio = false
            let executable = URL(fileURLWithPath: python)
            let worker = Process()
            worker.executableURL = executable.path.hasPrefix("/") ? executable :
                URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent(python)
            worker.arguments = ["training/play.py", "--checkpoint", checkpoint, "--key-threshold", String(keyConfidenceThreshold)]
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
            predictions = 0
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
            running = true
            startedAt = ProcessInfo.processInfo.systemUptime
            status = "Running — press Stop to release all inputs."
            monitorTask?.cancel()
            monitorTask = Task { @MainActor [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 300_000_000)
                    guard let self, self.running else { break }
                    self.updateDiagnostics()
                }
            }
        } catch {
            status = "Cannot start: \(error.localizedDescription)"
            await stop()
        }
    }

    func stop() async {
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
        process?.terminate()
        process = nil
        if let frameURL { try? FileManager.default.removeItem(at: frameURL) }
        frameURL = nil
        // Preserve the last captured context until the next play session starts.
        status = "Stopped. All AI-held inputs released."
    }

    nonisolated func stream(_ stream: SCStream, didStopWithError error: Error) {
        Task { @MainActor in await self.stop() }
    }

    nonisolated func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sampleBuffer.isValid,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        Task { @MainActor in self.capture(pixelBuffer) }
    }

    private func capture(_ buffer: CVPixelBuffer) {
        guard running, !waitingForPrediction, process?.isRunning == true else { return }
        let now = ProcessInfo.processInfo.systemUptime
        guard now-lastCapture >= 0.19 else { return }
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
            visualPreRoll.append((time: now, jpeg: data))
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
            guard let response = try? JSONDecoder().decode(PlayResponse.self, from: line) else { continue }
            if response.kind == "ready" {
                mouseMode = response.mouse_mode ?? "cursor"
                inferenceState = "Model ready"
            } else if response.kind == "prediction", let actions = response.actions {
                waitingForPrediction = false
                predictions += 1
                lastPredictionTime = ProcessInfo.processInfo.systemUptime
                predictionAge = "Just now"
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
                inferenceState = "Model error"
            }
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

    private func execute(_ action: PlayAction) {
        guard running else { return }
        if gamePID != 0 && NSWorkspace.shared.frontmostApplication?.processIdentifier != gamePID {
            suppressedActions += 1
            focusState = "Game not focused — input blocked"
            return
        }
        let source = CGEventSource(stateID: .hidSystemState)
        if action.kind == "key", let code = action.code, (0...127).contains(code), let down = action.down {
            if down == heldKeys.contains(code) { duplicateActions += 1; return }
            if let event = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(code), keyDown: down) {
                event.post(tap: .cghidEventTap)
                executedActions += 1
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
            CGEvent(mouseEventSource: source, mouseType: .mouseMoved,
                    mouseCursorPosition: point, mouseButton: .left)?.post(tap: .cghidEventTap)
            executedActions += 1
            lastExecuted = String(format: "Mouse dx %.3f dy %.3f", Double(dx/max(1,windowFrame.width)), Double(dy/max(1,windowFrame.height)))
            mouseHistory.append((dx: Double(dx/max(1,windowFrame.width)),
                                 dy: Double(dy/max(1,windowFrame.height)),
                                 time: ProcessInfo.processInfo.systemUptime))
            if mouseHistory.count > 200 { mouseHistory.removeFirst(mouseHistory.count-200) }
            mouseSampleID += 1
            mouseSamples.append(PlayMouseSample(id: mouseSampleID,
                dx: Double(dx/max(1,windowFrame.width)), dy: Double(dy/max(1,windowFrame.height))))
            if mouseSamples.count > 30 { mouseSamples.removeFirst(mouseSamples.count-30) }
        }
        if history.count > 200 { history.removeFirst(history.count-200) }
    }

    private func releaseAll() {
        let source = CGEventSource(stateID: .hidSystemState)
        for key in heldKeys {
            CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(key), keyDown: false)?.post(tap: .cghidEventTap)
        }
        for code in heldButtons {
            let button = CGMouseButton(rawValue: UInt32(code)) ?? .left
            let type: CGEventType = code == 0 ? .leftMouseUp : code == 1 ? .rightMouseUp : .otherMouseUp
            CGEvent(mouseEventSource: source, mouseType: type,
                    mouseCursorPosition: CGEvent(source: source)?.location ?? .zero,
                    mouseButton: button)?.post(tap: .cghidEventTap)
        }
        heldKeys.removeAll()
        heldButtons.removeAll()
        activeKeys = []
        activeButtons = []
        heldKeyConfidence = [:]
        heldButtonConfidence = [:]
        history.removeAll()
        mouseHistory.removeAll()
    }
    private func updateDiagnostics() {
        let now = ProcessInfo.processInfo.systemUptime
        let focused = gamePID == 0 || NSWorkspace.shared.frontmostApplication?.processIdentifier == gamePID
        focusState = focused ? "Game focused" : "Game not focused — input blocked"
        if lastPredictionTime > 0 {
            predictionAge = String(format: "%.1f s ago", now-lastPredictionTime)
        }
        if predictions > 0 && unchangedSince > 0 {
            let duration = now-unchangedSince
            stuckStatus = String(format: "Same predictions for %.1f s · %d recovery movements", duration, recoveryActions)
            // Do not inject when the game is unfocused or inference has stopped.
            // Limit recovery to one small cursor movement every two seconds.
            if duration >= 2.0 && now-lastRecoveryTime >= 2.0 &&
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
        if waitingForPrediction {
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
