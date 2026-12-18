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
    static func keyboardPressCounts(_ root: URL) -> [Int: Int] {
        let fm = FileManager.default
        var files: [URL] = []
        if let iterator = fm.enumerator(at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            while let file = iterator.nextObject() as? URL {
                if file.lastPathComponent == "frames" { iterator.skipDescendants(); continue }
                if file.lastPathComponent == "events.csv" { files.append(file) }
            }
        }
        let lock = NSLock()
        var total: [Int: Int] = [:]
        let workers = min(30, files.count)
        guard workers > 0 else { return [:] }
        DispatchQueue.concurrentPerform(iterations: workers) { worker in
        var counts: [Int: Int] = [:]
        for index in stride(from: worker, to: files.count, by: workers) {
            let file = files[index]
            guard let content = try? String(contentsOf: file, encoding: .utf8) else { continue }
            let lines = content.split(whereSeparator: \.isNewline)
            guard let header = lines.first?.split(separator: ",", omittingEmptySubsequences: false),
                  let type = header.firstIndex(of: "type"),
                  let key = header.firstIndex(of: "keycode") else { continue }
            let repeatIndex = header.firstIndex(of: "autorepeat")
            for line in lines.dropFirst() {
                let cells = line.split(separator: ",", omittingEmptySubsequences: false)
                guard cells.count > max(type,key), cells[type] == "key_down",
                      let code = numericCode(cells[key]) else { continue }
                if let index = repeatIndex, cells.count > index, (Double(cells[index]) ?? 0) != 0 { continue }
                counts[code, default: 0] += 1
            }
        }
        lock.lock()
        for (code, count) in counts { total[code, default: 0] += count }
        lock.unlock()
        }
        return total
    }

    static func read(_ root: URL, selectedKeys: Set<Int>? = nil) -> (counts: [InputCount], sessions: Int) {
        let fm = FileManager.default
        let directories: [URL]
        if fm.fileExists(atPath: root.appendingPathComponent("events.csv").path) {
            directories = [root]
        } else {
            directories = (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil,
                                                       options: [.skipsHiddenFiles]))?
                .filter { fm.fileExists(atPath: $0.appendingPathComponent("events.csv").path) } ?? []
        }
        let lock = NSLock()
        var totals: [String: (Int, Int)] = [:]
        var totalSessions = 0
        let workers = min(30, directories.count)
        guard workers > 0 else { return ([], 0) }
        DispatchQueue.concurrentPerform(iterations: workers) { worker in
        var counts: [String: (Int, Int)] = [:]
        var sessions = 0
        for index in stride(from: worker, to: directories.count, by: workers) {
            let directory = directories[index]
            let path = directory.appendingPathComponent("events.csv")
            guard let content = try? String(contentsOf: path, encoding: .utf8) else { continue }
            let lines = content.split(whereSeparator: \.isNewline)
            guard let header = lines.first?.split(separator: ",", omittingEmptySubsequences: false)
                .map(String.init),
                let typeIndex = header.firstIndex(of: "type"),
                let keyIndex = header.firstIndex(of: "keycode"),
                let buttonIndex = header.firstIndex(of: "button") else { continue }
            sessions += 1
            for line in lines.dropFirst() {
                let cells = line.split(separator: ",", omittingEmptySubsequences: false)
                guard cells.count > max(typeIndex, keyIndex, buttonIndex) else { continue }
                let type = String(cells[typeIndex])
                // Older recordings include repeated key-down events while a key is held.
                if type == "key_down", let repeatIndex = header.firstIndex(of: "autorepeat"),
                   cells.count > repeatIndex, (Double(cells[repeatIndex]) ?? 0) != 0 { continue }
                let label: String
                let down: Bool
                if type == "key_down" || type == "key_up" {
                    guard let code = numericCode(cells[keyIndex]) else { continue }
                    if let selectedKeys, !selectedKeys.contains(code) { continue }
                    label = keyName(code)
                    down = type == "key_down"
                } else if selectedKeys != nil { continue
                } else if type == "mouse_down" || type == "mouse_up" {
                    guard let code = numericCode(cells[buttonIndex]) else { continue }
                    label = code == 0 ? "Mouse left" : code == 1 ? "Mouse right" : "Mouse \(code)"
                    down = type.hasSuffix("_down")
                } else if type == "mouse_move" {
                    label = "Mouse movement"
                    down = true
                } else if type == "scroll" {
                    label = "Mouse scroll"
                    down = true
                } else { continue }
                var value = counts[label] ?? (0,0)
                if down { value.0 += 1 } else { value.1 += 1 }
                counts[label] = value
            }
        }
        lock.lock()
        totalSessions += sessions
        for (label, value) in counts {
            totals[label, default: (0,0)].0 += value.0
            totals[label, default: (0,0)].1 += value.1
        }
        lock.unlock()
        }
        var result: [InputCount] = []
        result.reserveCapacity(totals.count)
        for (label, values) in totals {
            result.append(InputCount(label: label, presses: values.0, releases: values.1))
        }
        result.sort { left, right in
            if left.total == right.total {
                return left.label < right.label
            }
            return left.total > right.total
        }
        return (result, totalSessions)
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
    @State private var counts: [InputCount] = []
    @State private var sessions = 0
    @State private var loading = true

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 4 : 8) {
            HStack {
                if compact { Label("Dataset input distribution", systemImage: "chart.xyaxis.line").font(.headline).lineLimit(1) } else { Text("Input event frequencies").font(.headline) }
                Spacer()
                Button("Refresh") { reload() }.controlSize(.small)
            }
            if loading {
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
        .task(id: directory.path + ":" + (selectedKeys?.sorted().map(String.init).joined(separator: ",") ?? "all")) { reload() }
    }

    private func reload() {
        loading = true
        let url = directory
        let keys = selectedKeys
        Task {
            let result = await Task.detached(priority: .utility) {
                InputFrequencyReader.read(url, selectedKeys: keys)
            }.value
            guard url == directory, keys == selectedKeys else { return }
            counts = result.counts
            sessions = result.sessions
            loading = false
        }
    }
}
