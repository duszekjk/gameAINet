import Foundation

/// Fixed-schema CSV logs. All timestamps are relative to monotonic system uptime.
final class EventLog {
    static let eventColumns = ["t","type","keycode","autorepeat","flags","x","y","relative_x","relative_y","normalized_x","normalized_y","button","click_count","scroll_x","scroll_y","normalized_dx","normalized_dy","raw_dx","raw_dy","normalized_raw_dx","normalized_raw_dy"]
    static let frameColumns = ["t","index","file","width","height","source_width","source_height","buffer_width","buffer_height","held_keys","held_mouse_buttons"]

    private let queue = DispatchQueue(label: "gameainet.eventlog")
    private var handle: FileHandle?
    private var mirrors: [EventLog] = []
    private let columns: [String]
    private let startedAt: TimeInterval

    init(url: URL, startedAt: TimeInterval, columns: [String]) throws {
        self.startedAt = startedAt
        self.columns = columns
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
        handle?.write(Data((columns.joined(separator: ",") + "\n").utf8))
    }

    func addMirror(_ mirror: EventLog) { mirrors.append(mirror) }

    func append(_ payload: [String: JSONValue], at timestamp: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        for mirror in mirrors { mirror.append(payload, at: timestamp) }
        queue.async { [self] in
            var value = payload
            value["t"] = .number(max(0, timestamp - startedAt))
            let row = columns.map { column -> String in
                guard let entry = value[column] else { return "" }
                let raw: String
                switch entry {
                case .string(let s): raw = s
                case .number(let n): raw = String(n)
                case .bool(let b): raw = b ? "1" : "0"
                }
                if raw.contains(",") || raw.contains("\n") || raw.contains("\"") {
                    return "\"" + raw.replacingOccurrences(of: "\"", with: "\"\"") + "\""
                }
                return raw
            }.joined(separator: ",") + "\n"
            handle?.write(Data(row.utf8))
        }
    }

    func close() {
        for mirror in mirrors { mirror.close() }
        mirrors.removeAll()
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
