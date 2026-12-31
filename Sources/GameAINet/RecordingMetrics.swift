import Foundation

struct RecordingSnapshot {
    var frames = 0
    var bytes: Int64 = 0
    var keys = 0
    var moves = 0
    var clicks = 0
    var scrolls = 0
    var sensorSamples = 0
    var elapsed: TimeInterval = 0
    var framesPerSecond: [Int] = []
    var eventsPerSecond: [Int] = []
    var fpsHistory: [Int] = []
    var eventRateHistory: [Int] = []
    var frameHistory: [Int] = []
    var inputHistory: [Int] = []
}

final class RecordingMetrics {
    private let lock = NSLock()
    private var data = RecordingSnapshot()
    private var started = ProcessInfo.processInfo.systemUptime
    private var finished: TimeInterval?

    func reset() {
        lock.lock(); defer { lock.unlock() }
        data = RecordingSnapshot()
        started = ProcessInfo.processInfo.systemUptime
        finished = nil
    }

    func finish() {
        lock.lock(); defer { lock.unlock() }
        finished = ProcessInfo.processInfo.systemUptime
    }

    func recordFrame(bytes: Int64) {
        lock.lock(); defer { lock.unlock() }
        data.frames += 1
        data.bytes += bytes
        let second = max(0, Int(ProcessInfo.processInfo.systemUptime - started))
        while data.fpsHistory.count <= second { data.fpsHistory.append(0) }
        data.fpsHistory[second] += 1
        let minute = max(0, Int((ProcessInfo.processInfo.systemUptime - started) / 60))
        while data.frameHistory.count <= minute { data.frameHistory.append(0) }
        data.frameHistory[minute] += 1
        let second = max(0, Int(ProcessInfo.processInfo.systemUptime - started))
        while data.framesPerSecond.count <= second { data.framesPerSecond.append(0) }
        data.framesPerSecond[second] += 1
    }

    func recordInput(_ type: String) {
        lock.lock(); defer { lock.unlock() }
        switch type {
        case "key_down": data.keys += 1
        case "mouse_move", "mouse_drag": data.moves += 1
        case "mouse_down": data.clicks += 1
        case "scroll": data.scrolls += 1
        case "sensor": data.sensorSamples += 1
        default: return
        }
        let second = max(0, Int(ProcessInfo.processInfo.systemUptime - started))
        while data.eventRateHistory.count <= second { data.eventRateHistory.append(0) }
        data.eventRateHistory[second] += 1
        let minute = max(0, Int((ProcessInfo.processInfo.systemUptime - started) / 60))
        while data.inputHistory.count <= minute { data.inputHistory.append(0) }
        data.inputHistory[minute] += 1
        let second = max(0, Int(ProcessInfo.processInfo.systemUptime - started))
        while data.eventsPerSecond.count <= second { data.eventsPerSecond.append(0) }
        data.eventsPerSecond[second] += 1
    }

    func snapshot() -> RecordingSnapshot {
        lock.lock(); defer { lock.unlock() }
        var copy = data
        copy.elapsed = max(0, (finished ?? ProcessInfo.processInfo.systemUptime) - started)
        let completed = Int(copy.elapsed)
        copy.framesPerSecond = Array(copy.framesPerSecond.prefix(completed))
        copy.eventsPerSecond = Array(copy.eventsPerSecond.prefix(completed))
        if copy.framesPerSecond.count < completed { copy.framesPerSecond += Array(repeating: 0, count: completed - copy.framesPerSecond.count) }
        if copy.eventsPerSecond.count < completed { copy.eventsPerSecond += Array(repeating: 0, count: completed - copy.eventsPerSecond.count) }
        let completed = Int(copy.elapsed)
        copy.fpsHistory = Array(copy.fpsHistory.prefix(completed))
        copy.eventRateHistory = Array(copy.eventRateHistory.prefix(completed))
        if copy.fpsHistory.count < completed { copy.fpsHistory += Array(repeating: 0, count: completed - copy.fpsHistory.count) }
        if copy.eventRateHistory.count < completed { copy.eventRateHistory += Array(repeating: 0, count: completed - copy.eventRateHistory.count) }
        return copy
    }
}
