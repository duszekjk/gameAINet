#if os(iOS)
import AVFoundation
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Captures independently timestamped camera streams into the existing frame CSV format.
final class MobileCameraRecorder: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    struct Camera: Identifiable {
        let id: String
        let name: String
    }

    private struct Stream {
        let directory: URL
        let log: EventLog
        var index = 0
        var lastTime = -Double.infinity
    }

    private let queue = DispatchQueue(label: "gameainet.mobile.camera", qos: .userInitiated)
    private let context = CIContext()
    private var session: AVCaptureSession?
    private var streams: [ObjectIdentifier: Stream] = [:]
    private var configuration = RecorderConfiguration()
    private var metrics: RecordingMetrics?
    private var startedAt: TimeInterval = 0
    private var failure: ((String) -> Void)?
    private var observers: [NSObjectProtocol] = []

    private static func discovery() -> AVCaptureDevice.DiscoverySession {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInWideAngleCamera, .builtInUltraWideCamera,
                                                       .builtInTelephotoCamera, .builtInTrueDepthCamera],
                                         mediaType: .video, position: .unspecified)
    }

    static func cameras() -> [Camera] {
        discovery().devices.map { Camera(id: $0.uniqueID, name: $0.localizedName) }
    }

    static func supportsCombination(_ ids: [String]) -> Bool {
        guard !ids.isEmpty, Set(ids).count == ids.count else { return false }
        let discovery = discovery()
        let devices = discovery.devices.filter { ids.contains($0.uniqueID) }
        guard devices.count == ids.count else { return false }
        if ids.count == 1 { return true }
        return AVCaptureMultiCamSession.isMultiCamSupported &&
            discovery.supportedMultiCamDeviceSets.contains { Set(devices).isSubset(of: $0) }
    }

    func start(ids: [String], directory: URL, startedAt: TimeInterval,
               configuration: RecorderConfiguration, metrics: RecordingMetrics,
               onFailure: @escaping (String) -> Void) async throws {
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            throw error("Camera permission was denied.")
        }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    try self.configure(ids: ids, directory: directory, startedAt: startedAt,
                                       configuration: configuration, metrics: metrics, onFailure: onFailure)
                    continuation.resume()
                } catch {
                    self.cleanup()
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func error(_ message: String) -> NSError {
        NSError(domain: "GameAINet.MobileCamera", code: 1,
                userInfo: [NSLocalizedDescriptionKey: message])
    }

    private func configure(ids: [String], directory: URL, startedAt: TimeInterval,
                           configuration: RecorderConfiguration, metrics: RecordingMetrics,
                           onFailure: @escaping (String) -> Void) throws {
        guard session == nil else { throw error("Camera recording is already active.") }
        guard Self.supportsCombination(ids) else { throw error("Unsupported camera combination.") }
        self.configuration = configuration
        self.metrics = metrics
        self.startedAt = startedAt
        self.failure = onFailure
        let capture: AVCaptureSession = ids.count > 1 ? AVCaptureMultiCamSession() : AVCaptureSession()
        session = capture
        capture.beginConfiguration()
        do {
            if ids.count == 1 && capture.canSetSessionPreset(.high) { capture.sessionPreset = .high }
            let devices = Self.discovery().devices
            for (index, id) in ids.enumerated() {
                guard let device = devices.first(where: { $0.uniqueID == id }) else {
                    throw error("Selected camera is unavailable.")
                }
                let input = try AVCaptureDeviceInput(device: device)
                let output = AVCaptureVideoDataOutput()
                output.alwaysDiscardsLateVideoFrames = true
                output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                guard capture.canAddInput(input) else { throw error("Cannot add camera input.") }
                capture.addInputWithNoConnections(input)
                guard capture.canAddOutput(output) else { throw error("Cannot add camera output.") }
                capture.addOutputWithNoConnections(output)
                guard let port = input.ports.first(where: { $0.mediaType == .video }) else {
                    throw error("Camera has no video port.")
                }
                let connection = AVCaptureConnection(inputPorts: [port], output: output)
                guard capture.canAddConnection(connection) else { throw error("Cannot connect camera stream.") }
                capture.addConnection(connection)
                let root = index == 0 ? directory : directory.appendingPathComponent("cameras/camera_\(index)")
                let frames = root.appendingPathComponent("frames")
                try FileManager.default.createDirectory(at: frames, withIntermediateDirectories: true)
                let log = try EventLog(url: root.appendingPathComponent("frames.csv"), startedAt: startedAt,
                                       columns: EventLog.frameColumns)
                streams[ObjectIdentifier(output)] = Stream(directory: frames, log: log)
                output.setSampleBufferDelegate(self, queue: queue)
            }
            if let multi = capture as? AVCaptureMultiCamSession, multi.hardwareCost > 1 {
                throw error("Camera combination exceeds the device hardware budget.")
            }
            let manifest = try JSONSerialization.data(withJSONObject: ids.enumerated().map { index, id in
                ["id": id, "name": devices.first(where: { $0.uniqueID == id })?.localizedName ?? id,
                 "path": index == 0 ? "." : "cameras/camera_\(index)"]
            }, options: [.prettyPrinted, .sortedKeys])
            try manifest.write(to: directory.appendingPathComponent("cameras.json"), options: .atomic)
        } catch {
            capture.commitConfiguration()
            throw error
        }
        capture.commitConfiguration()
        let center = NotificationCenter.default
        observers.append(center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: capture, queue: nil) { [weak self] notification in
            let message = (notification.userInfo?[AVCaptureSessionErrorKey] as? Error)?.localizedDescription ?? "Camera runtime error."
            self?.queue.async { [weak self] in self?.failure?(message) }
        })
        observers.append(center.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: capture, queue: nil) { [weak self] _ in
            self?.queue.async { [weak self] in self?.failure?("Camera capture was interrupted.") }
        })
        capture.startRunning()
        guard capture.isRunning else { throw error("Camera session failed to start.") }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        let key = ObjectIdentifier(output)
        guard var stream = streams[key], let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let time = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        guard time.isFinite, time >= startedAt else { return }
        let fps = min(120, max(0.1, configuration.framesPerSecond.isFinite ? configuration.framesPerSecond : 5))
        guard time - stream.lastTime >= 1 / fps - 0.0001 else { return }
        let image = CIImage(cvPixelBuffer: buffer)
        let size = configuration.outputDimensions(for: image.extent.size)
        let scaled = image.transformed(by: CGAffineTransform(scaleX: size.width / image.extent.width,
                                                             y: size.height / image.extent.height))
        guard let cg = context.createCGImage(scaled, from: scaled.extent) else { return }
        let name = String(format: "%08d.%@", stream.index, configuration.imageEncoding.fileExtension)
        let url = stream.directory.appendingPathComponent(name)
        let type = configuration.imageEncoding == .jpeg ? UTType.jpeg.identifier : UTType.png.identifier
        guard let writer = CGImageDestinationCreateWithURL(url as CFURL, type as CFString, 1, nil) else {
            failure?("Cannot create camera frame file."); cleanup(); return
        }
        let options = [kCGImageDestinationLossyCompressionQuality: configuration.jpegQuality] as CFDictionary
        CGImageDestinationAddImage(writer, cg, configuration.imageEncoding == .jpeg ? options : nil)
        guard CGImageDestinationFinalize(writer) else {
            failure?("Cannot write camera frame."); cleanup(); return
        }
        stream.log.append(["index": .number(Double(stream.index)), "file": .string("frames/" + name),
                           "width": .number(Double(cg.width)), "height": .number(Double(cg.height)),
                           "source_width": .number(Double(CVPixelBufferGetWidth(buffer))),
                           "source_height": .number(Double(CVPixelBufferGetHeight(buffer))),
                           "held_keys": .string(""), "held_mouse_buttons": .string("")], at: time)
        let bytes = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        metrics?.recordFrame(bytes: Int64(bytes))
        stream.index += 1
        stream.lastTime = time
        streams[key] = stream
    }

    func stop() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            queue.async { self.cleanup(); continuation.resume() }
        }
    }

    private func cleanup() {
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
        observers.removeAll()
        session?.stopRunning()
        session = nil
        for stream in streams.values { stream.log.close() }
        streams.removeAll()
        metrics = nil
        failure = nil
    }
}
#endif
