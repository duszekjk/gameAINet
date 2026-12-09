import AppKit
import CoreGraphics
import CoreImage
import Foundation
import ScreenCaptureKit

private struct PlayAction: Decodable {
    let kind: String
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
}

@MainActor
final class PlayController: NSObject, ObservableObject, SCStreamOutput, SCStreamDelegate {
    @Published var targets: [CaptureTarget] = []
    @Published var selectedTargetID = ""
    @Published var checkpoint = ""
    @Published var python = ".venv/bin/python"
    @Published var status = "Select a game window and a trained checkpoint."
    @Published var running = false
    @Published var predictions = 0

    private var stream: SCStream?
    private var process: Process?
    private var input: FileHandle?
    private var output: FileHandle?
    private var pending = Data()
    private var waitingForPrediction = false
    private var generation = 0
    private var scheduled: Task<Void, Never>?
    private var heldKeys = Set<Int>()
    private var heldButtons = Set<Int>()
    private var history: [(code: String, down: Bool, time: TimeInterval)] = []
    private var frameURL: URL?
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
            worker.arguments = ["training/play.py", "--checkpoint", checkpoint]
            worker.currentDirectoryURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            let toWorker = Pipe(), fromWorker = Pipe()
            worker.standardInput = toWorker
            worker.standardOutput = fromWorker
            worker.standardError = Pipe()
            try worker.run()
            process = worker
            input = toWorker.fileHandleForWriting
            output = fromWorker.fileHandleForReading
            pending = Data()
            waitingForPrediction = false
            predictions = 0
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
        releaseAll()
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
        waitingForPrediction = true
        do {
            let image = CIImage(cvPixelBuffer: buffer)
            guard let cg = imageContext.createCGImage(image, from: image.extent),
                  let data = NSBitmapImageRep(cgImage: cg).representation(using: .jpeg, properties: [.compressionFactor: 0.75]) else {
                waitingForPrediction = false; return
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

    private func consume(_ data: Data, token: Int) {
        guard token == generation else { return }
        pending.append(data)
        while let end = pending.firstIndex(of: 10) {
            let line = Data(pending.prefix(upTo: end))
            pending.removeSubrange(...end)
            guard let response = try? JSONDecoder().decode(PlayResponse.self, from: line) else { continue }
            if response.kind == "ready" {
                mouseMode = response.mouse_mode ?? "cursor"
            } else if response.kind == "prediction", let actions = response.actions {
                waitingForPrediction = false
                predictions += 1
                scheduled?.cancel()
                let sequence = generation
                let ordered = actions.sorted { $0.delay < $1.delay }
                scheduled = Task { @MainActor [weak self] in
                    let origin = ProcessInfo.processInfo.systemUptime
                    for action in ordered {
                        guard let self, self.running, self.generation == sequence, !Task.isCancelled else { return }
                        let wait = origin + max(0,action.delay) - ProcessInfo.processInfo.systemUptime
                        if wait > 0 { try? await Task.sleep(nanoseconds: UInt64(wait*1_000_000_000)) }
                        guard self.running, self.generation == sequence, !Task.isCancelled else { return }
                        self.execute(action)
                    }
                }
            } else if response.kind == "error" {
                waitingForPrediction = false
                status = response.message ?? "Inference error"
            }
        }
    }

    private func execute(_ action: PlayAction) {
        guard running else { return }
        if gamePID != 0 && NSWorkspace.shared.frontmostApplication?.processIdentifier != gamePID {
            if ProcessInfo.processInfo.systemUptime - startedAt > 5 {
                Task { await stop() }
            }
            return
        }
        let source = CGEventSource(stateID: .hidSystemState)
        if action.kind == "key", let code = action.code, (0...127).contains(code), let down = action.down {
            if down == heldKeys.contains(code) { return }
            if let event = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(code), keyDown: down) {
                event.post(tap: .cghidEventTap)
                if down { heldKeys.insert(code) } else { heldKeys.remove(code) }
                history.append(("k\(code)",down,ProcessInfo.processInfo.systemUptime))
            }
        } else if action.kind == "button", let code = action.code, (0...2).contains(code), let down = action.down {
            if down == heldButtons.contains(code) { return }
            let button = CGMouseButton(rawValue: UInt32(code)) ?? .left
            let type: CGEventType = code == 0 ? (down ? .leftMouseDown : .leftMouseUp) :
                code == 1 ? (down ? .rightMouseDown : .rightMouseUp) : (down ? .otherMouseDown : .otherMouseUp)
            if let event = CGEvent(mouseEventSource: source, mouseType: type,
                                   mouseCursorPosition: CGEvent(source: nil)?.location ?? .zero, mouseButton: button) {
                event.post(tap: .cghidEventTap)
                if down { heldButtons.insert(code) } else { heldButtons.remove(code) }
                history.append(("b\(code)",down,ProcessInfo.processInfo.systemUptime))
            }
        } else if action.kind == "move" {
            let location = CGEvent(source: source)?.location ?? .zero
            let dx = CGFloat(max(-1,min(1,action.dx ?? 0)))*windowFrame.width
            let dy = CGFloat(max(-1,min(1,action.dy ?? 0)))*windowFrame.height
            let point = CGPoint(x: location.x+dx,y: location.y+dy)
            CGEvent(mouseEventSource: source, mouseType: .mouseMoved,
                    mouseCursorPosition: point, mouseButton: .left)?.post(tap: .cghidEventTap)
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
        history.removeAll()
    }
}
