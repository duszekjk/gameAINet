import Foundation
import SwiftUI
import Charts

private struct InputCount: Identifiable {
    let label: String
    let presses: Int
    let releases: Int
    var id: String { label }
    var total: Int { presses + releases }
}

private enum InputFrequencyReader {
    static func read(_ root: URL) -> (counts: [InputCount], sessions: Int) {
        let fm = FileManager.default
        let directories: [URL]
        if fm.fileExists(atPath: root.appendingPathComponent("events.csv").path) {
            directories = [root]
        } else {
            directories = (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil,
                                                       options: [.skipsHiddenFiles]))?
                .filter { fm.fileExists(atPath: $0.appendingPathComponent("events.csv").path) } ?? []
        }
        var counts: [String: (Int, Int)] = [:]
        var sessions = 0
        for directory in directories {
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
                let label: String
                let down: Bool
                if type == "key_down" || type == "key_up" {
                    guard let code = Int(cells[keyIndex]) else { continue }
                    label = keyName(code)
                    down = type == "key_down"
                } else if type == "left_mouse_down" || type == "left_mouse_up" ||
                          type == "right_mouse_down" || type == "right_mouse_up" ||
                          type == "other_mouse_down" || type == "other_mouse_up" {
                    let code = Int(cells[buttonIndex]) ?? (type.hasPrefix("left") ? 0 : type.hasPrefix("right") ? 1 : 2)
                    label = code == 0 ? "Mouse left" : code == 1 ? "Mouse right" : "Mouse \(code)"
                    down = type.hasSuffix("_down")
                } else { continue }
                var value = counts[label] ?? (0,0)
                if down { value.0 += 1 } else { value.1 += 1 }
                counts[label] = value
            }
        }
        let result = counts.map { InputCount(label: $0.key, presses: $0.value.0, releases: $0.value.1) }
            .sorted { $0.total == $1.total ? $0.label < $1.label : $0.total > $1.total }
        return (result, sessions)
    }

    private static func keyName(_ code: Int) -> String {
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
    @State private var counts: [InputCount] = []
    @State private var sessions = 0
    @State private var loading = true

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Input event frequencies").font(.headline)
                Spacer()
                Button("Refresh") { reload() }
            }
            if loading {
                ProgressView("Counting recorded inputs…")
            } else if counts.isEmpty {
                Text("No recorded keyboard or mouse-button events found.")
                    .foregroundStyle(.secondary)
            } else {
                Text("\(sessions) recording(s) · Counts are actual key/button down and up events, not time held.")
                    .font(.caption).foregroundStyle(.secondary)
                Chart(counts) { item in
                    BarMark(x: .value("Input", item.label),
                            y: .value("Events", item.total))
                        .annotation(position: .top, alignment: .center) {
                            Text(item.total.formatted()).font(.caption2).monospacedDigit()
                        }
                }
                .chartXScale(domain: counts.map(\.label))
                .frame(height: 230)
                .chartScrollableAxes(.horizontal)
                .chartXVisibleDomain(length: min(counts.count, 10))
                .chartXAxis {
                    AxisMarks(values: .automatic) { _ in
                        AxisValueLabel(orientation: .vertical)
                    }
                }
                Text("Down / Up counts").font(.caption).foregroundStyle(.secondary)
                ForEach(counts) { item in
                    HStack {
                        Text(item.label)
                        Spacer()
                        Text("\(item.presses) / \(item.releases)")
                            .monospacedDigit().foregroundStyle(.secondary)
                    }.font(.caption)
                }
            }
        }
        .task(id: directory.path) { reload() }
    }

    private func reload() {
        loading = true
        let url = directory
        Task {
            let result = await Task.detached(priority: .utility) {
                InputFrequencyReader.read(url)
            }.value
            guard url == directory else { return }
            counts = result.counts
            sessions = result.sessions
            loading = false
        }
    }
}
