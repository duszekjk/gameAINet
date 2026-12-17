import AVFoundation
import AppKit
import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

enum RecorderError: LocalizedError {
    case permissions(String)
    case configuration(String)
    var errorDescription: String? {
        switch self {
        case .permissions(let message), .configuration(let message): return message
        }
    }
}

@MainActor
final class Recorder: NSObject, ObservableObject, SCStreamOutput, SCStreamDelegate {
    @Published var configuration = RecorderConfiguration()
    @Published var availableTargets: [CaptureTarget] = []
    private var restoringTarget = false
    private func sourceKey(_ id: String) -> String {
        id.hasPrefix("window:") ? "GameAINet.capture.windowName" : "GameAINet.capture.displayName"
    }
    private func stableSourceName(_ target: CaptureTarget) -> String {
        target.name.replacingOccurrences(of: #" \[\d+×\d+ pt\]$"#, with: "", options: .regularExpression)
    }
    @Published var selectedTargetID = "" {
        didSet {
            guard !restoringTarget, let target = availableTargets.first(where: { $0.id == selectedTargetID }) else { return }
            UserDefaults.standard.set(stableSourceName(target), forKey: sourceKey(target.id))
        }
    }
    @Published var selectedSourceDimensions = ""
    @Published var isRecording = false
    @Published var isWaiting = false
    private var startGeneration = 0
    private var waitingApplicationName: String?
    private var recordingDestination: URL?
    private var reconnecting = false
    private var reconnectGeneration = 0
    private var intentionalStop = false
    @Published var status = "Ready"
    @Published var errorText: String?
    @Published var lastSessionURL: URL?

    let metrics = RecordingMetrics()
    @Published var statistics = RecordingSnapshot()
    private var stream: SCStream?
    private var audioWriter: AVAssetWriter?
    private var audioInput: AVAssetWriterInput?
    private let audioQueue = DispatchQueue(label: "gameainet.audio", qos: .utility)
    private var events: EventLog?
    private var frames: EventLog?
    private var input: InputMonitor?
    private var frameDirectory: URL?
    private var streamFrameDirectories: [URL] = []
    private var streamFrameLogs: [EventLog] = []
    private var streamFrameCounts: [Int] = []
    private var captureFrameIndex = 0
    private var sessionStart = 0.0
    private var frameIndex = 0
    private var lastFrameTime = -Double.infinity
    private var activeConfiguration = RecorderConfiguration()
    private var sourceRect = CGRect.zero
    private var captureOrigin = CGPoint.zero
    private var captureSize = CGSize.zero
    private let imageContext = CIContext()
    private let frameQueue = DispatchQueue(label: "gameainet.frames", qos: .userInitiated)

    func refreshStatistics() { statistics = metrics.snapshot() }

    private var targetRefreshGeneration = 0

    func refreshTargets() async {
        guard !isRecording, !isWaiting else { return }
        targetRefreshGeneration += 1
        let generation = targetRefreshGeneration
        let area = configuration.area
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            guard generation == targetRefreshGeneration, area == configuration.area, !isRecording, !isWaiting else { return }
            let displays = content.displays.map { CaptureTarget(kind: .display($0.displayID),
                name: "Display \($0.displayID) — \($0.width)×\($0.height)") }
            let windows = content.windows.filter { $0.frame.width > 100 && $0.frame.height > 100 }
                .sorted { $0.frame.width * $0.frame.height > $1.frame.width * $1.frame.height }
                .map { CaptureTarget(kind: .window($0.windowID),
                    name: "\($0.owningApplication?.applicationName ?? "App") — \($0.title ?? "Window") [\(Int($0.frame.width))×\(Int($0.frame.height)) pt]") }
            let targets = area == .window ? windows : displays
            let key = area == .window ? "GameAINet.capture.windowName" : "GameAINet.capture.displayName"
            let remembered = UserDefaults.standard.string(forKey: key)
            let matching = targets.filter { stableSourceName($0) == remembered }
            let current = targets.first { $0.id == selectedTargetID }
            let resolved = current.flatMap { target in
                remembered == nil || stableSourceName(target) == remembered ? target : nil
            } ?? (matching.count == 1 ? matching.first : nil)
            restoringTarget = true
            availableTargets = targets
            selectedTargetID = resolved?.id ?? ""
            restoringTarget = false
            selectedSourceDimensions = resolved?.name ?? (remembered.map { "Waiting for \($0)" } ?? "")
            errorText = nil
        } catch {
            guard generation == targetRefreshGeneration, !isRecording, !isWaiting else { return }
            errorText = "Source refresh failed: \(error.localizedDescription)"
        }
    }

    func cancelWaiting() {
        guard isWaiting else { return }
        reconnectGeneration += 1
        startGeneration += 1
        isWaiting = false
        status = "Ready"
        waitingApplicationName = nil
    }

    func start(destination: URL) async {
        guard !isRecording && !isWaiting else { return }
        intentionalStop = false
        recordingDestination = destination
        startGeneration += 1
        let generation = startGeneration
        errorText = nil
        status = "Preparing…"
        do {
            let config = configuration
            targetRefreshGeneration += 1
            var selectedID = selectedTargetID
            let selectedName = availableTargets.first(where: { $0.id == selectedID && $0.id.hasPrefix("window:") }).map(stableSourceName)
                ?? UserDefaults.standard.string(forKey: "GameAINet.capture.windowName")
            let applicationName = selectedName?.components(separatedBy: " — ").first
                ?? waitingApplicationName
            waitingApplicationName = applicationName
            if config.area == .window && applicationName == nil {
                throw RecorderError.configuration("Select a game window before starting recording; the selected source is no longer available.")
            }
            var content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: config.area == .window)
            if config.area == .window {
                isWaiting = true
                while generation == startGeneration {
                    // A recreated game window gets a new window ID. Match the
                    // selected application instead of waiting forever on the old ID.
                    let candidates = content.windows.filter { window in
                        window.owningApplication?.applicationName == applicationName &&
                        window.isOnScreen
                    }
                    let preferred = candidates.first(where: { "window:\($0.windowID)" == selectedID })
                    let exact = candidates.filter {
                        "\($0.owningApplication?.applicationName ?? "App") — \($0.title ?? "Window")" == selectedName
                    }
                    let window = preferred ?? (exact.count == 1 ? exact.first : nil)
                    if let window {
                        selectedSourceDimensions = "\(Int(window.frame.width))×\(Int(window.frame.height)) pt"
                        status = "Detected game: \(selectedSourceDimensions)"
                        if window.frame.width > 600 && window.frame.height > 600 {
                            selectedID = "window:\(window.windowID)"
                            let resolved = CaptureTarget(kind: .window(window.windowID),
                                name: "\(window.owningApplication?.applicationName ?? "App") — \(window.title ?? "Window") [\(Int(window.frame.width))×\(Int(window.frame.height)) pt]")
                            if let index = availableTargets.firstIndex(where: { $0.id == resolved.id }) {
                                availableTargets[index] = resolved
                            } else {
                                availableTargets.append(resolved)
                            }
                            selectedTargetID = selectedID
                            UserDefaults.standard.set(stableSourceName(resolved), forKey: sourceKey(resolved.id))
                            break
                        }
                        status = "Waiting for game window >600×600 pt; detected \(selectedSourceDimensions)"
                    } else {
                        selectedSourceDimensions = "No visible game window"
                        status = "Waiting for visible game window (\(applicationName ?? "unknown application"))"
                    }
                    try await Task.sleep(nanoseconds: 2_000_000_000)
                    guard generation == startGeneration else { return }
                    content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
                }
                guard generation == startGeneration else { return }
                isWaiting = false
                status = "Preparing…"
            }
            guard generation == startGeneration else { return }
            let target: CaptureTarget?
            if config.area == .window {
                target = content.windows.first(where: { "window:\($0.windowID)" == selectedID }).map {
                    CaptureTarget(kind: .window($0.windowID), name: $0.title ?? "Window")
                }
            } else {
                target = content.displays.first(where: { "display:\($0.displayID)" == selectedID }).map {
                    CaptureTarget(kind: .display($0.displayID), name: "Display")
                }
            }
            guard let target else { throw RecorderError.configuration("Select a valid capture source and refresh the list.") }

            let filter: SCContentFilter
            let width: Int
            let height: Int
            switch target.kind {
            case .display(let id):
                guard let display = content.displays.first(where: { $0.displayID == id }) else {
                    throw RecorderError.configuration("Display disappeared.")
                }
                filter = SCContentFilter(display: display, excludingWindows: [])
                width = display.width; height = display.height
                captureOrigin = CGPoint(x: display.frame.minX, y: display.frame.minY)
            case .window(let id):
                guard let window = content.windows.first(where: { $0.windowID == id }) else {
                    throw RecorderError.configuration("Window disappeared.")
                }
                guard window.frame.width > 600 && window.frame.height > 600 else {
                    throw RecorderError.configuration("Selected window is only \(Int(window.frame.width))×\(Int(window.frame.height)) points. This appears to be a small auxiliary window, not the game. Choose the main game window (look for approximately 1024×768) and try again.")
                }
                filter = SCContentFilter(desktopIndependentWindow: window)
                // SCWindow.frame is measured in points; request Retina pixels before resizing.
                let scale = NSScreen.screens.map(\.backingScaleFactor).max() ?? 1
                width = max(1, Int(ceil(window.frame.width * scale)))
                height = max(1, Int(ceil(window.frame.height * scale)))
                captureOrigin = window.frame.origin
            }

            var rect = CGRect(x: 0, y: 0, width: width, height: height)
            if config.area == .center {
                rect = config.centerCrop(for: CGSize(width: width, height: height))
                captureOrigin.x += rect.minX
                captureOrigin.y += rect.minY
            }
            sourceRect = rect
            captureSize = rect.size
            let output = config.outputDimensions(for: rect.size)
            let streamConfig = SCStreamConfiguration()
            streamConfig.width = max(1, Int(rect.width))
            streamConfig.height = max(1, Int(rect.height))
            let streamCount = min(10, max(1, config.parallelRecordingStreams ?? 1))
            let captureFPS = config.framesPerSecond * Double(streamCount)
            guard captureFPS <= 120 else { throw RecorderError.configuration("Total capture FPS must not exceed 120.") }
            streamConfig.minimumFrameInterval = CMTime(seconds: 1.0 / captureFPS, preferredTimescale: 60_000)
            streamConfig.pixelFormat = kCVPixelFormatType_32BGRA
            streamConfig.queueDepth = 3
            streamConfig.showsCursor = false
            streamConfig.capturesAudio = config.captureGameAudio
            streamConfig.excludesCurrentProcessAudio = true
            if config.area == .center {
                streamConfig.sourceRect = rect
            }

            try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
            let date = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
            let session = destination.appendingPathComponent("session_\(date)_\(UUID().uuidString.prefix(6))", isDirectory: true)
            let groupID = UUID().uuidString
            var sessions: [URL] = [session]
            if streamCount > 1 {
                sessions += (1..<streamCount).map { offset in
                    destination.appendingPathComponent("session_\(date)_\(groupID.prefix(6))_stream_\(offset + 1)", isDirectory: true)
                }
            }
            let frameDirs = sessions.map { $0.appendingPathComponent("frames", isDirectory: true) }
            for dir in frameDirs { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
            let frameDir = frameDirs[0]

            let startTime = ProcessInfo.processInfo.systemUptime
            let metadata: [String: Any] = [
                "format_version": 2,
                "log_format": "csv",
                "resize_mode": "stretch",
                "started_at_utc": ISO8601DateFormatter().string(from: Date()),
                "clock": "process_system_uptime",
                "capture_target": target.name,
                "capture_requested_width": width,
                "capture_requested_height": height,
                "capture_area": config.area.rawValue,
                "center_aspect_ratio": config.area == .center ? config.centerRatio : 0,
                "center_crop_fraction": config.area == .center ? config.centerFraction : 0,
                "source_rect": ["x": rect.minX, "y": rect.minY, "width": rect.width, "height": rect.height],
                "output_width": Int(output.width),
                "output_height": Int(output.height),
                "fps": config.framesPerSecond,
                "capture_fps": captureFPS,
                "parallel_recording_streams": streamCount,
                "recording_group_id": groupID,
                "image_format": config.imageEncoding.fileExtension,
                "audio": ["enabled": config.captureGameAudio, "file": "game_audio.m4a", "sample_rate": 16000, "channels": 1, "codec": "aac", "bitrate": 24000],
                "recording_configuration": [
                    "keyboard": config.captureKeyboard,
                    "mouse_movement": config.captureMouseMovement,
                    "mouse_buttons": config.captureMouseButtons,
                    "scroll": config.captureScroll
                ]
            ]
            for (offset, folder) in sessions.enumerated() {
                var streamMetadata = metadata
                streamMetadata["recording_stream_index"] = offset
                if offset > 0 { streamMetadata["audio"] = ["enabled": false] }
                try JSONSerialization.data(withJSONObject: streamMetadata, options: [.prettyPrinted, .sortedKeys])
                    .write(to: folder.appendingPathComponent("metadata.json"), options: .atomic)
            }

            let eventLog = try EventLog(url: session.appendingPathComponent("events.csv"), startedAt: startTime, columns: EventLog.eventColumns)
            let frameLogs = try sessions.map {
                try EventLog(url: $0.appendingPathComponent("frames.csv"), startedAt: startTime, columns: EventLog.frameColumns)
            }
            let frameLog = frameLogs[0]
            let extraEventLogs = try sessions.dropFirst().map {
                try EventLog(url: $0.appendingPathComponent("events.csv"), startedAt: startTime, columns: EventLog.eventColumns)
            }
            for log in extraEventLogs { eventLog.addMirror(log) }
            let monitor = InputMonitor(log: eventLog, configuration: config, origin: captureOrigin, captureSize: captureSize, metrics: metrics)
            do { try monitor.start() } catch {
                eventLog.close(); frameLog.close()
                throw error
            }
            if config.captureGameAudio {
                let writer = try AVAssetWriter(outputURL: session.appendingPathComponent("game_audio.m4a"), fileType: .m4a)
                let input = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                    AVFormatIDKey: Int(kAudioFormatMPEG4AAC),
                    AVSampleRateKey: 16000,
                    AVNumberOfChannelsKey: 1,
                    AVEncoderBitRateKey: 24000
                ])
                input.expectsMediaDataInRealTime = true
                guard writer.canAdd(input) else { throw RecorderError.configuration("Cannot configure low-bitrate game audio recording.") }
                writer.add(input)
                audioWriter = writer
                audioInput = input
            }
            let stream = SCStream(filter: filter, configuration: streamConfig, delegate: self)
            do {
                try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: frameQueue)
                if config.captureGameAudio { try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue) }
                try await stream.startCapture()
            } catch {
                monitor.stop()
                audioWriter?.cancelWriting()
                audioWriter = nil; audioInput = nil
                eventLog.close(); frameLog.close()
                throw error
            }

            metrics.reset()
            statistics = metrics.snapshot()
            self.events = eventLog
            self.frames = frameLog
            self.input = monitor
            self.stream = stream
            self.frameDirectory = frameDir
            self.streamFrameDirectories = frameDirs
            self.streamFrameLogs = frameLogs
            self.streamFrameCounts = Array(repeating: 0, count: streamCount)
            self.captureFrameIndex = 0
            self.sessionStart = startTime
            self.frameIndex = 0
            self.lastFrameTime = -Double.infinity
            self.activeConfiguration = config
            self.lastSessionURL = session
            self.isRecording = true
            self.status = "Recording…"
            self.playRecordingCue("Glass")
        } catch {
            guard generation == startGeneration else { return }
            isWaiting = false
            status = "Ready"
            errorText = error.localizedDescription
        }
    }

    func stop() async {
        await finishRecording(interrupted: false)
    }

    private func finishRecording(interrupted: Bool) async {
        reconnectGeneration += 1
        guard isRecording else { return }
        guard !intentionalStop else { return }
        intentionalStop = true
        status = "Stopping…"
        if interrupted { playRecordingCue("Basso") }
        let recordedDuration = metrics.snapshot().elapsed
        let minimumDuration = Double(activeConfiguration.minimumRecordingSeconds ?? 10)
        let sessionFolders = streamFrameDirectories.map { $0.deletingLastPathComponent() }
        input?.stop()
        input = nil
        if let stream {
            try? await stream.stopCapture()
        }
        frameQueue.sync {}
        audioQueue.sync {}
        if let writer = audioWriter {
            if writer.status == .writing {
                audioInput?.markAsFinished()
                await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                    writer.finishWriting { continuation.resume() }
                }
            } else {
                writer.cancelWriting()
            }
        }
        audioWriter = nil
        audioInput = nil
        events?.close()
        for log in streamFrameLogs { log.close() }
        streamFrameLogs.removeAll()
        streamFrameDirectories.removeAll()
        streamFrameCounts.removeAll()
        events = nil
        frames = nil
        stream = nil
        frameDirectory = nil
        metrics.finish()
        statistics = metrics.snapshot()
        isRecording = false
        if !interrupted { playRecordingCue("Pop") }
        status = "Stopped — \(frameIndex) frames"
        if minimumDuration > 0 && recordedDuration < minimumDuration {
            var failures: [String] = []
            for folder in sessionFolders {
                do { try FileManager.default.removeItem(at: folder) }
                catch { failures.append(error.localizedDescription) }
            }
            if failures.isEmpty {
                lastSessionURL = nil
                status = "Discarded short recording (\(String(format: "%.1f", recordedDuration)) s)"
            } else {
                errorText = "Short recording cleanup failed: " + failures.joined(separator: "; ")
            }
        }
    }

    // Retain the player for the entire asynchronous playback.
    private var recordingCuePlayer: AVAudioPlayer?

    private func playRecordingCue(_ name: String) {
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
            recordingCuePlayer?.stop()
            let player = try AVAudioPlayer(data: wav)
            recordingCuePlayer = player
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

    nonisolated func stream(_ stream: SCStream, didStopWithError error: Error) {
        Task { @MainActor in
            guard self.stream === stream, self.isRecording, !self.intentionalStop,
                  !self.reconnecting else { return }
            if self.activeConfiguration.area == .window {
                await self.recoverWindowCapture(reason: error.localizedDescription)
            } else {
                self.errorText = "Capture stopped: \(error.localizedDescription)"
                await self.finishRecording(interrupted: true)
            }
        }
    }

    private func recoverWindowCapture(reason: String) async {
        guard !reconnecting, isRecording, !intentionalStop,
              let destination = recordingDestination else { return }
        reconnecting = true
        // Window IDs can change when a game recreates its renderer. Preserve the
        // selected title, not just its ephemeral ScreenCaptureKit window ID.
        let savedName = UserDefaults.standard.string(forKey: "GameAINet.capture.windowName")
            ?? availableTargets.first(where: { $0.id == selectedTargetID }).map(stableSourceName)
        let savedApplication = waitingApplicationName
        await finishRecording(interrupted: true) // Finalize the interrupted session before opening another.
        let generation = reconnectGeneration
        intentionalStop = false
        waitingApplicationName = savedApplication
        errorText = "Capture interrupted: \(reason). Reconnecting automatically."
        isWaiting = true
        while generation == reconnectGeneration && !Task.isCancelled {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(
                    false, onScreenWindowsOnly: false)
                guard generation == reconnectGeneration else { break }
                let targets = content.windows.filter { $0.frame.width > 100 && $0.frame.height > 100 }
                    .sorted { $0.frame.width * $0.frame.height > $1.frame.width * $1.frame.height }
                    .map { CaptureTarget(kind: .window($0.windowID),
                        name: "\($0.owningApplication?.applicationName ?? "App") — \($0.title ?? "Window") [\(Int($0.frame.width))×\(Int($0.frame.height)) pt]") }
                restoringTarget = true
                availableTargets = targets
                let matches = targets.filter {
                    (savedName != nil && stableSourceName($0) == savedName) ||
                    (savedName == nil && $0.name.components(separatedBy: " — ").first == savedApplication)
                }
                let candidate = matches.count == 1 ? matches.first : nil
                selectedTargetID = candidate?.id ?? ""
                selectedSourceDimensions = candidate?.name ?? "Waiting for \(savedName ?? savedApplication ?? "game window")"
                restoringTarget = false
                if let candidate,
                   let window = content.windows.first(where: { candidate.id == "window:\($0.windowID)" }),
                   window.isOnScreen && window.frame.width > 600 && window.frame.height > 600 {
                    isWaiting = false
                    reconnecting = false
                    errorText = nil
                    status = "Game window reconnected; restarting capture…"
                    await start(destination: destination)
                    return
                }
                status = "Waiting to reconnect to game window…"
            } catch {
                status = "Window refresh failed; retrying…"
            }
            try? await Task.sleep(nanoseconds: 2_000_000_000)
        }
        isWaiting = false
        reconnecting = false
    }

    nonisolated func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        if type == .audio {
            guard sampleBuffer.isValid else { return }
            Task { @MainActor in self.saveAudio(sampleBuffer) }
            return
        }
        guard type == .screen, sampleBuffer.isValid,
              let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[String: Any]]
        var contentRect: CGRect?
        if let info = attachments?.first,
           let rect = info[SCStreamFrameInfo.contentRect.rawValue] as? CGRect {
            contentRect = rect
        } else if let info = attachments?.first,
                  let rect = info[SCStreamFrameInfo.contentRect.rawValue] as? NSValue {
            contentRect = rect.rectValue
        }
        Task { @MainActor in
            self.saveFrame(buffer, contentRect: contentRect)
        }
    }

    private func saveAudio(_ sampleBuffer: CMSampleBuffer) {
        guard isRecording, let writer = audioWriter, let input = audioInput else { return }
        if writer.status == .unknown {
            guard writer.startWriting() else {
                errorText = "Audio encoder failed: \(writer.error?.localizedDescription ?? "Unknown error")"
                return
            }
            writer.startSession(atSourceTime: CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
        }
        if writer.status == .writing && input.isReadyForMoreMediaData {
            _ = input.append(sampleBuffer)
        }
    }

    private func saveFrame(_ buffer: CVPixelBuffer, contentRect: CGRect?) {
        guard isRecording, !streamFrameDirectories.isEmpty, !streamFrameLogs.isEmpty else { return }
        let timestamp = ProcessInfo.processInfo.systemUptime
        let streamCount = streamFrameDirectories.count
        let captureFPS = activeConfiguration.framesPerSecond * Double(streamCount)
        guard timestamp - lastFrameTime >= 1.0 / captureFPS * 0.9 else { return }
        lastFrameTime = timestamp
        let image = CIImage(cvPixelBuffer: buffer)
        // Crop ScreenCaptureKit padding before independently scaling each axis.
        var content = image
        if let rect = contentRect, rect.width > 0, rect.height > 0 {
            let bounds = image.extent
            let candidate = CGRect(x: rect.minX, y: bounds.height - rect.maxY,
                                   width: rect.width, height: rect.height).intersection(bounds)
            if candidate.width > 0 && candidate.height > 0 {
                content = image.cropped(to: candidate)
            }
        }
        let size = activeConfiguration.outputDimensions(for: content.extent.size)
        let scaled = content.transformed(by: CGAffineTransform(translationX: -content.extent.minX, y: -content.extent.minY))
            .transformed(by: CGAffineTransform(scaleX: size.width / content.extent.width,
                                               y: size.height / content.extent.height))
            .cropped(to: CGRect(origin: .zero, size: size))
        let color = CGColorSpaceCreateDeviceRGB()
        let extensionName = activeConfiguration.imageEncoding.fileExtension
        let streamIndex = captureFrameIndex % streamCount
        let localIndex = streamFrameCounts[streamIndex]
        let filename = String(format: "%06d.%@", localIndex, extensionName)
        let url = streamFrameDirectories[streamIndex].appendingPathComponent(filename)
        do {
            switch activeConfiguration.imageEncoding {
            case .jpeg:
                try imageContext.writeJPEGRepresentation(of: scaled, to: url, colorSpace: color,
                    options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): activeConfiguration.jpegQuality])
            case .png:
                try imageContext.writePNGRepresentation(of: scaled, to: url, format: .RGBA8,
                    colorSpace: color)
            }
            let held = input?.heldState() ?? (keys: [Int](), buttons: [Int]())
            streamFrameLogs[streamIndex].append(["source_width": .number(Double(content.extent.width)),
                           "source_height": .number(Double(content.extent.height)),
                           "buffer_width": .number(Double(CVPixelBufferGetWidth(buffer))),
                           "buffer_height": .number(Double(CVPixelBufferGetHeight(buffer))),
                           "held_keys": .string(held.keys.map(String.init).joined(separator: ";")),
                           "held_mouse_buttons": .string(held.buttons.map(String.init).joined(separator: ";")),
                           "file": .string("frames/" + filename),
                           "index": .number(Double(localIndex)),
                           "width": .number(Double(size.width)),
                           "height": .number(Double(size.height))], at: timestamp)
            let bytes = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value ?? 0
            metrics.recordFrame(bytes: bytes)
            frameIndex += 1
            captureFrameIndex += 1
            streamFrameCounts[streamIndex] += 1
        } catch {
            errorText = "Could not write frame: \(error.localizedDescription)"
        }
    }
}
