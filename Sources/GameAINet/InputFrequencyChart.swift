import Foundation
import SwiftUI
import Charts

struct InputCount: Identifiable {
    let label: String
    let presses: Int
    let releases: Int
    var id: String { label }
    var total: Int { presses + releases }
}

enum InputFrequencyReader {
    struct Counts: Codable {
        var presses = 0
        var releases = 0
        mutating func add(_ other: Counts) {
            presses += other.presses
            releases += other.releases
        }
    }

    struct Statistics: Codable {
        var keyboard: [Int: Counts] = [:]
        var mouse: [String: Counts] = [:]
        var sessions = 0
        mutating func add(_ other: Statistics) {
            for (key, value) in other.keyboard { keyboard[key, default: Counts()].add(value) }
            for (key, value) in other.mouse { mouse[key, default: Counts()].add(value) }
            sessions += other.sessions
        }
        var keyPresses: [Int: Int] { keyboard.compactMapValues { $0.presses > 0 ? $0.presses : nil } }
        func chart(selectedKeys: Set<Int>?) -> [InputCount] {
            var values = selectedKeys == nil ? mouse : [:]
            for (key, count) in keyboard where selectedKeys == nil || selectedKeys!.contains(key) {
                values[InputFrequencyReader.keyName(key), default: Counts()].add(count)
            }
            return values.map { InputCount(label: $0.key, presses: $0.value.presses, releases: $0.value.releases) }
                .sorted { $0.total == $1.total ? $0.label < $1.label : $0.total > $1.total }
        }
    }

    private struct Fingerprint: Codable, Equatable {
        let bytes: Int
        let modified: Date
    }
    private struct SessionCache: Codable {
        let version: Int
        let fingerprint: Fingerprint
        let statistics: Statistics
    }
    private struct DatasetCache: Codable {
        let version: Int
        let statistics: Statistics
    }
    private static let version = 1
    private static let lock = NSLock()

    private static func fingerprint(_ url: URL) -> Fingerprint? {
        guard let values = try? url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey]),
              let size = values.fileSize, let date = values.contentModificationDate else { return nil }
        return Fingerprint(bytes: size, modified: date)
    }
    private static func load<T: Decodable>(_ type: T.Type, _ url: URL) -> T? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }
    private static func save<T: Encodable>(_ value: T, _ url: URL) {
        guard let data = try? JSONEncoder().encode(value) else { return }
        try? data.write(to: url, options: .atomic)
    }
    private static func datasetURL(_ root: URL) -> URL {
        root.appendingPathComponent(".input-statistics.json")
    }
    static func cached(_ root: URL) -> Statistics? {
        guard let cache = load(DatasetCache.self, datasetURL(root)), cache.version == version else { return nil }
        return cache.statistics
    }
    static func statistics(_ root: URL) -> Statistics {
        // Serialize refreshes from the chart and keyboard selector.
        lock.lock()
        defer { lock.unlock() }
        let fm = FileManager.default
        var files: [URL] = []
        if let iterator = fm.enumerator(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            while let file = iterator.nextObject() as? URL {
                if ["frames", "cameras", "preprocessed", "checkpoints"].contains(file.lastPathComponent) {
                    iterator.skipDescendants()
                    continue
                }
                if file.lastPathComponent == "events.csv" { files.append(file) }
            }
        }
        var total = Statistics()
        let mergeLock = NSLock()
        let workers = min(8, files.count)
        if workers > 0 {
            DispatchQueue.concurrentPerform(iterations: workers) { worker in
                var partial = Statistics()
                for index in stride(from: worker, to: files.count, by: workers) {
                    let file = files[index]
                    guard let before = fingerprint(file) else { continue }
                    let cacheURL = file.deletingLastPathComponent().appendingPathComponent(".session-input-statistics.json")
                    if let cache = load(SessionCache.self, cacheURL), cache.version == version, cache.fingerprint == before {
                        partial.add(cache.statistics)
                    } else if let result = parse(file) {
                        partial.add(result)
                        if fingerprint(file) == before {
                            save(SessionCache(version: version, fingerprint: before, statistics: result), cacheURL)
                        }
                    }
                }
                mergeLock.lock()
                total.add(partial)
                mergeLock.unlock()
            }
        }
        save(DatasetCache(version: version, statistics: total), datasetURL(root))
        return total
    }

    static func keyboardPressCounts(_ root: URL) -> [Int: Int] { statistics(root).keyPresses }
    static func read(_ root: URL, selectedKeys: Set<Int>? = nil) -> (counts: [InputCount], sessions: Int) {
        let result = statistics(root)
        return (result.chart(selectedKeys: selectedKeys), result.sessions)
    }

    private static func parse(_ file: URL) -> Statistics? {
        guard let content = try? String(contentsOf: file, encoding: .utf8) else { return nil }
        let lines = content.split(whereSeparator: \.isNewline)
        guard let header = lines.first?.split(separator: ",", omittingEmptySubsequences: false),
              let type = header.firstIndex(of: "type") else { return nil }
        let key = header.firstIndex(of: "keycode")
        let button = header.firstIndex(of: "button")
        let repeatIndex = header.firstIndex(of: "autorepeat")
        var result = Statistics()
        result.sessions = 1
        for line in lines.dropFirst() {
            let cells = line.split(separator: ",", omittingEmptySubsequences: false)
            guard cells.count > type else { continue }
            switch cells[type] {
            case "key_down", "key_up":
                guard let key, cells.count > key, let code = numericCode(cells[key]) else { continue }
                if cells[type] == "key_down" {
                    if let repeatIndex, cells.count > repeatIndex, (Double(cells[repeatIndex]) ?? 0) != 0 { continue }
                    result.keyboard[code, default: Counts()].presses += 1
                } else { result.keyboard[code, default: Counts()].releases += 1 }
            case "mouse_down", "mouse_up":
                guard let button, cells.count > button, let code = numericCode(cells[button]) else { continue }
                let label = code == 0 ? "Mouse left" : code == 1 ? "Mouse right" : "Mouse \(code)"
                if cells[type] == "mouse_down" { result.mouse[label, default: Counts()].presses += 1 }
                else { result.mouse[label, default: Counts()].releases += 1 }
            case "mouse_move": result.mouse["Mouse movement", default: Counts()].presses += 1
            case "scroll": result.mouse["Mouse scroll", default: Counts()].presses += 1
            default: continue
            }
        }
        return result
    }

    private static func numericCode(_ value: Substring) -> Int? {
        // EventLog writes numeric JSONValue values as e.g. "13.0", not "13".
        guard let number = Double(value), number.isFinite,
              number >= 0, number <= 65535, number.rounded() == number else { return nil }
        return Int(number)
    }

    static func keyName(_ code: Int) -> String {
        let common: [Int: String] = [
            0:"A",1:"S",2:"D",3:"F",4:"H",5:"G",6:"Z",7:"X",8:"C",9:"V",
            11:"B",12:"Q",13:"W",14:"E",15:"R",16:"Y",17:"T",
            31:"O",32:"U",34:"I",35:"P",37:"L",38:"J",40:"K",45:"N",46:"M",
            49:"Space",36:"Return",53:"Escape",48:"Tab",
            123:"Left",124:"Right",125:"Down",126:"Up"
        ]
        return common[code] ?? "Key \(code)"
    }
}

struct InputFrequencyChart: View {
    let directory: URL
    var selectedKeys: Set<Int>? = nil
    var compact = false
    var showsTitle = true
    @State private var statistics: InputFrequencyReader.Statistics?
    private var counts: [InputCount] { statistics?.chart(selectedKeys: selectedKeys) ?? [] }
    private var sessions: Int { statistics?.sessions ?? 0 }
    @State private var loading = true

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 4 : 8) {
            HStack {
                if compact { Label("Dataset input distribution", systemImage: "chart.xyaxis.line").font(.headline).lineLimit(1) } else { if showsTitle { Text("Input event frequencies").font(.headline) } }
                Spacer()
                Button("Refresh") { reload() }.controlSize(.small)
            }
            if loading && statistics == nil {
                ProgressView("Counting recorded inputs…")
            } else if counts.isEmpty {
                Text("No recorded keyboard or mouse-button events found.")
                    .foregroundStyle(.secondary)
            } else {
                HStack(spacing: 8) {
                    Text(compact ? "\(sessions) recordings · Event counts, no key repeats" : "\(sessions) recording(s) · Keyboard/button bars exclude OS key autorepeat; movement and scrolling bars count recorded events, not time held.")
                    .font(.caption).foregroundStyle(.secondary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.7)
                    Spacer(minLength: 4)
                    HStack(spacing: 4) {
                        RoundedRectangle(cornerRadius: 2).fill(Color.blue).frame(width: 9, height: 9)
                        Text("Down / events")
                        RoundedRectangle(cornerRadius: 2).fill(Color.orange).frame(width: 9, height: 9)
                        Text("Up")
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: true, vertical: false)
                }
                ScrollView(.horizontal) {
                    Chart(counts) { item in
                        BarMark(x: .value("Input", item.label),
                                yStart: .value("Start", 0),
                                yEnd: .value("End", item.presses))
                            .foregroundStyle(by: .value("Event", "Down / events"))
                            .annotation(position: .overlay) {
                                if item.presses > 0 { Text(item.presses.formatted()).font(.caption2).monospacedDigit().foregroundStyle(.white) }
                            }
                        BarMark(x: .value("Input", item.label),
                                yStart: .value("Start", item.presses),
                                yEnd: .value("End", item.total))
                            .foregroundStyle(by: .value("Event", "Up"))
                            .annotation(position: .overlay) {
                                if item.releases > 0 { Text(item.releases.formatted()).font(.caption2).monospacedDigit().foregroundStyle(.white) }
                            }
                    }
                    .chartForegroundStyleScale(["Down / events": Color.blue, "Up": Color.orange])
                    .chartLegend(.hidden)
                    .chartXScale(domain: counts.map(\.label))
                    .chartYScale(domain: 0...max(1, counts.map(\.total).max() ?? 0))
                     .chartYAxisLabel(compact ? "Events" : "Recorded events")
                     .frame(width: compact ? max(520, CGFloat(counts.count) * 72) : max(540, CGFloat(counts.count) * 74), height: compact ? 215 : 310)
                .chartXAxis {
                    AxisMarks(values: .automatic) { _ in
                        AxisValueLabel(orientation: .horizontal)
                    }
                }
                }

            }
        }
        .task(id: directory.path) { reload() }
    }

    private func reload() {
        let url = directory
        statistics = InputFrequencyReader.cached(url)
        loading = true
        Task {
            let result = await Task.detached(priority: .utility) {
                InputFrequencyReader.statistics(url)
            }.value
            guard url == directory else { return }
            statistics = result
            loading = false
        }
    }
}
