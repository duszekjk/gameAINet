import AppKit
import Foundation

/// All timestamps derive from system uptime (monotonic), not wall-clock time.
final class EventLog {
    private let queue = DispatchQueue(label: "gameainet.eventlog")
    private var handle: FileHandle?
    private let encoder = JSONEncoder()
    private let startedAt: TimeInterval

    init(url: URL, startedAt: TimeInterval) throws {
        self.startedAt = startedAt
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
    }

    func append(_ payload: [String: JSONValue], at timestamp: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        queue.async { [self] in
            var value = payload
            value["t"] = .number(max(0, timestamp - startedAt))
            guard let data = try? encoder.encode(value) else { return }
            handle?.write(data + Data([0x0A]))
        }
    }

    func close() {
        queue.sync {
            try? handle?.close()
            handle = nil
        }
    }
}

enum JSONValue: Encodable {
    case string(String)
    case number(Double)
    case bool(Bool)

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .bool(let value): try container.encode(value)
        }
    }
}
