import AppKit
import CoreGraphics
import Foundation

final class InputMonitor {
    private let stateLock = NSLock()
    // AI-synthesized events are never human demonstrations.
    static let aiEventMarker: Int64 = 0x4741494E4554
    private var heldKeys = Set<Int>()
    private var heldButtons = Set<Int>()
    private var previousMouseLocation: CGPoint?
    private var accumulatedDX = 0.0
    private var accumulatedDY = 0.0
    private var rawDX = 0.0
    private var rawDY = 0.0
    private var latestMouseLocation: CGPoint?
    private var lastMouseEmission: TimeInterval?
    private let mouseSampleInterval = 0.1
    private var tap: CFMachPort?
    private var source: CFRunLoopSource?
    private var runLoop: CFRunLoop?
    private let metrics: RecordingMetrics
    private let log: EventLog
    private let config: RecorderConfiguration
    private let origin: CGPoint
    private let captureSize: CGSize

    init(log: EventLog, configuration: RecorderConfiguration, origin: CGPoint, captureSize: CGSize, metrics: RecordingMetrics) {
        self.metrics = metrics
        self.log = log
        self.config = configuration
        self.origin = origin
        self.captureSize = captureSize
    }

    func start() throws {
        var types: [CGEventType] = []
        if config.captureKeyboard { types += [.keyDown, .keyUp, .flagsChanged] }
        if config.captureMouseMovement { types += [.mouseMoved, .leftMouseDragged, .rightMouseDragged, .otherMouseDragged] }
        if config.captureMouseButtons { types += [.leftMouseDown, .leftMouseUp, .rightMouseDown, .rightMouseUp, .otherMouseDown, .otherMouseUp] }
        if config.captureScroll { types.append(.scrollWheel) }
        guard !types.isEmpty else { return }

        let mask = types.reduce(CGEventMask(0)) { $0 | (CGEventMask(1) << $1.rawValue) }
        let context = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: { _, type, event, userInfo in
                guard let userInfo else { return Unmanaged.passUnretained(event) }
                let monitor = Unmanaged<InputMonitor>.fromOpaque(userInfo).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    if let tap = monitor.tap { CGEvent.tapEnable(tap: tap, enable: true) }
                } else {
                    monitor.process(type: type, event: event)
                }
                return Unmanaged.passUnretained(event)
            },
            userInfo: context
        ) else {
            throw RecorderError.permissions("Input Monitoring permission is required. Enable it in System Settings → Privacy & Security → Input Monitoring, then restart the app.")
        }
        self.tap = tap
        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        self.source = source
        let loop = CFRunLoopGetMain()
        self.runLoop = loop
        CFRunLoopAddSource(loop, source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
    }

    func heldState() -> (keys: [Int], buttons: [Int]) {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (heldKeys.sorted(), heldButtons.sorted())
    }

    func stop() {
        if let source, let runLoop { CFRunLoopRemoveSource(runLoop, source, .commonModes) }
        if let tap { CGEvent.tapEnable(tap: tap, enable: false) }
        flushMouseMovement(at: ProcessInfo.processInfo.systemUptime)
        source = nil
        tap = nil
        runLoop = nil
    }

    private func process(type: CGEventType, event: CGEvent) {
        if event.getIntegerValueField(.eventSourceUserData) == Self.aiEventMarker { return }
        // The global recording shortcut is a control signal, not a training action.
        if (type == .keyDown || type == .keyUp),
           event.getIntegerValueField(.keyboardEventKeycode) == 10 {
            return
        }
        // Key autorepeat is not a new press; it must not become a training transition.
        if type == .keyDown && event.getIntegerValueField(.keyboardEventAutorepeat) != 0 { return }
        stateLock.lock()
        let key = Int(event.getIntegerValueField(.keyboardEventKeycode))
        let button = Int(event.getIntegerValueField(.mouseEventButtonNumber))
        switch type {
        case .keyDown: heldKeys.insert(key)
        case .keyUp: heldKeys.remove(key)
        case .leftMouseDown, .rightMouseDown, .otherMouseDown: heldButtons.insert(button)
        case .leftMouseUp, .rightMouseUp, .otherMouseUp: heldButtons.remove(button)
        default: break
        }
        stateLock.unlock()
        let time = ProcessInfo.processInfo.systemUptime
        let location = event.location
        if type == .mouseMoved || type == .leftMouseDragged ||
           type == .rightMouseDragged || type == .otherMouseDragged {
            if let previous = previousMouseLocation {
                accumulatedDX += Double(location.x - previous.x) / Double(max(1, captureSize.width))
                accumulatedDY += Double(location.y - previous.y) / Double(max(1, captureSize.height))
            }
            rawDX += Double(event.getIntegerValueField(.mouseEventDeltaX))
            rawDY += Double(event.getIntegerValueField(.mouseEventDeltaY))
            previousMouseLocation = location
            latestMouseLocation = location
            if lastMouseEmission == nil { lastMouseEmission = time }
            if time - (lastMouseEmission ?? time) >= mouseSampleInterval {
                flushMouseMovement(at: time)
            }
            return
        }
        var item: [String: JSONValue] = [
            "type": .string(eventName(type)),
            "x": .number(Double(location.x)),
            "y": .number(Double(location.y)),
            "relative_x": .number(Double(location.x - origin.x)),
            "relative_y": .number(Double(location.y - origin.y)),
            "normalized_x": .number(Double((location.x - origin.x) / max(1, captureSize.width))),
            "normalized_y": .number(Double((location.y - origin.y) / max(1, captureSize.height)))
        ]
        switch type {
        case .keyDown, .keyUp, .flagsChanged:
            item["keycode"] = .number(Double(event.getIntegerValueField(.keyboardEventKeycode)))
            item["autorepeat"] = .bool(event.getIntegerValueField(.keyboardEventAutorepeat) != 0)
            item["flags"] = .number(Double(event.flags.rawValue))
        case .leftMouseDown, .leftMouseUp, .rightMouseDown, .rightMouseUp, .otherMouseDown, .otherMouseUp:
            item["button"] = .number(Double(event.getIntegerValueField(.mouseEventButtonNumber)))
            item["click_count"] = .number(Double(event.getIntegerValueField(.mouseEventClickState)))
        case .scrollWheel:
            item["scroll_x"] = .number(Double(event.getDoubleValueField(.scrollWheelEventPointDeltaAxis2)))
            item["scroll_y"] = .number(Double(event.getDoubleValueField(.scrollWheelEventPointDeltaAxis1)))
        default: break
        }
        metrics.recordInput(eventName(type))
        log.append(item, at: time)
    }

    private func flushMouseMovement(at time: TimeInterval) {
        guard accumulatedDX != 0 || accumulatedDY != 0 || rawDX != 0 || rawDY != 0 else {
            lastMouseEmission = time
            return
        }
        let dx = accumulatedDX
        let dy = accumulatedDY
        let deviceDX = rawDX
        let deviceDY = rawDY
        rawDX = 0
        rawDY = 0
        accumulatedDX = 0
        accumulatedDY = 0
        lastMouseEmission = time
        let position = latestMouseLocation ?? .zero
        log.append(["type": .string("mouse_move"),
                    "normalized_dx": .number(dx),
                    "normalized_dy": .number(dy),
                    "raw_dx": .number(deviceDX),
                    "raw_dy": .number(deviceDY),
                    "normalized_raw_dx": .number(deviceDX / Double(max(1, captureSize.width))),
                    "normalized_raw_dy": .number(deviceDY / Double(max(1, captureSize.height))),
                    "x": .number(Double(position.x)),
                    "y": .number(Double(position.y)),
                    "normalized_x": .number(Double((position.x - origin.x) / max(1, captureSize.width))),
                    "normalized_y": .number(Double((position.y - origin.y) / max(1, captureSize.height)))], at: time)
        metrics.recordInput("mouse_move")
    }

    private func eventName(_ event: CGEventType) -> String {
        switch event {
        case .keyDown: return "key_down"
        case .keyUp: return "key_up"
        case .flagsChanged: return "flags_changed"
        case .mouseMoved: return "mouse_move"
        case .leftMouseDragged, .rightMouseDragged, .otherMouseDragged: return "mouse_drag"
        case .leftMouseDown, .rightMouseDown, .otherMouseDown: return "mouse_down"
        case .leftMouseUp, .rightMouseUp, .otherMouseUp: return "mouse_up"
        case .scrollWheel: return "scroll"
        default: return "unknown"
        }
    }
}
