import SwiftUI
import AppKit

private struct WorkspaceScreenshotKey: EnvironmentKey {
    static let defaultValue: NSImage? = nil
}
extension EnvironmentValues {
    var workspaceScreenshot: NSImage? {
        get { self[WorkspaceScreenshotKey.self] }
        set { self[WorkspaceScreenshotKey.self] = newValue }
    }
}

enum WorkspacePanelKind {
    case settings, metric, chart, preview
    var padding: CGFloat {
        switch self {
        case .metric: 12
        case .preview: 10
        default: 16
        }
    }
}

struct WorkspaceGrid<Content: View>: View {
    var minimumWidth: CGFloat = 300
    var spacing: CGFloat = 14
    @ViewBuilder var content: () -> Content

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: minimumWidth), spacing: spacing, alignment: .top)], alignment: .leading, spacing: spacing) {
            content()
        }
    }
}

struct WorkspacePanel<Content: View>: View {
    let title: String
    let icon: String
    var kind: WorkspacePanelKind = .settings
    @ViewBuilder var content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(title, systemImage: icon)
                .font(.headline)
                .foregroundStyle(.secondary)
            content()
        }
        .padding(kind.padding)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .glassEffect(in: .rect(cornerRadius: 18))
    }
}

struct WorkspaceSurface<Content: View>: View {
    @Environment(\.workspaceScreenshot) private var screenshot
    @Environment(\.colorScheme) private var colorScheme
    var accent: Color = .blue
    @ViewBuilder var content: () -> Content

    var body: some View {
        ZStack {
            (colorScheme == .dark ? Color.black : Color.white).ignoresSafeArea()
            if let screenshot {
                GeometryReader { proxy in
                    Image(nsImage: screenshot).resizable().scaledToFill()
                        .frame(width: proxy.size.width, height: proxy.size.height)
                        .clipped()
                        .overlay(Color.white.opacity(colorScheme == .dark ? 0.06 : 0.22))
                }.clipped().transition(.opacity).allowsHitTesting(false)
                    .ignoresSafeArea()
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 16) { content() }
                    .padding(18)
                    .frame(maxWidth: .infinity)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct WorkspaceGlassBar<Content: View>: View {
    @ViewBuilder var content: () -> Content

    var body: some View {
        HStack(spacing: 12) { content() }
            .controlSize(.regular)
        .padding(10)
        .glassEffect(in: .rect(cornerRadius: 18))
    }
}

struct WorkspaceMetric: View {
    let label: String
    let value: String
    var icon: String = "chart.bar"

    var body: some View {
        WorkspacePanel(title: label, icon: icon, kind: .metric) {
            Text(value)
                .font(.system(.title, design: .rounded, weight: .semibold))
                .monospacedDigit()
                .contentTransition(.numericText())
                .animation(.smooth, value: value)
                .lineLimit(1)
                .minimumScaleFactor(0.6)
        }
    }
}

enum WorkspaceCellSize: Int {
    case tiny = 1, small = 2, medium = 4, large = 8
}

private struct WorkspaceCellSizeKey: LayoutValueKey {
    static let defaultValue: WorkspaceCellSize = .medium
}

extension View {
    func workspaceCell(_ size: WorkspaceCellSize) -> some View {
        layoutValue(key: WorkspaceCellSizeKey.self, value: size)
    }
}

/// Packs mixed-size tiles into a responsive occupancy grid.
/// The viewport determines column count; content can increase row height.
struct WorkspaceMosaic: Layout {
    var viewport: CGSize
    var spacing: CGFloat = 12
    var minimumUnit: CGFloat = 125

    private struct Placement {
        var index: Int
        var column: Int
        var row: Int
        var width: Int
        var height: Int
    }

    private func plan(width: CGFloat, subviews: Subviews) -> (Int, CGFloat, CGFloat, [Placement]) {
        let aspect = width / max(viewport.height, 1)
        // Four horizontal units per full plot. Increase plot columns
        // with viewport aspect ratio, subject to readable minimum widths.
        _ = aspect
        let availableUnits = max(1, Int((width + spacing) / (minimumUnit + spacing)))
        let columns = max(1, availableUnits)
        let unit = max(1, (width - CGFloat(columns - 1) * spacing) / CGFloat(columns))
        var occupied = Set<Int>()
        var placements: [Placement] = []
        var rowHeight: CGFloat = max(90, unit * 0.85)
        for (index, view) in subviews.enumerated() {
            let area = view[WorkspaceCellSizeKey.self].rawValue
            let span = min(columns, area == 8 ? 4 : area == 4 ? 2 : area == 2 ? 2 : 1)
            let rows = max(1, (area + span - 1) / span)
            var row = 0
            var column = 0
            while true {
                if column + span <= columns &&
                    (row..<(row + rows)).allSatisfy({ y in
                        (column..<(column + span)).allSatisfy { x in !occupied.contains(y * columns + x) }
                    }) { break }
                column += 1
                if column >= columns { column = 0; row += 1 }
            }
            for y in row..<(row + rows) {
                for x in column..<(column + span) { occupied.insert(y * columns + x) }
            }
            let tileWidth = CGFloat(span) * unit + CGFloat(span - 1) * spacing
            let ideal = view.sizeThatFits(ProposedViewSize(width: tileWidth, height: nil))
            if ideal.height.isFinite {
                rowHeight = max(rowHeight, (ideal.height - CGFloat(rows - 1) * spacing) / CGFloat(rows))
            }
            placements.append(Placement(index: index, column: column, row: row, width: span, height: rows))
        }
        return (columns, unit, rowHeight, placements)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let proposed = proposal.width ?? viewport.width
        let width = max(1, proposed.isFinite ? proposed : viewport.width)
        let (_, _, rowHeight, placements) = plan(width: width, subviews: subviews)
        let rows = placements.map { $0.row + $0.height }.max() ?? 0
        return CGSize(width: width, height: max(0, CGFloat(rows) * (rowHeight + spacing) - spacing))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let (_, unit, rowHeight, placements) = plan(width: bounds.width, subviews: subviews)
        for p in placements {
            subviews[p.index].place(
                at: CGPoint(x: bounds.minX + CGFloat(p.column) * (unit + spacing), y: bounds.minY + CGFloat(p.row) * (rowHeight + spacing)),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: CGFloat(p.width) * (unit + spacing) - spacing, height: CGFloat(p.height) * (rowHeight + spacing) - spacing)
            )
        }
    }
}

struct WorkspaceSettingsColumns<Content: View>: View {
    var expanded: Bool
    @ViewBuilder var content: () -> Content

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 155), spacing: 12, alignment: .topLeading)], alignment: .leading, spacing: 12) {
            content()
        }
        .controlSize(.regular)
    }
}

struct WorkspaceAction: View {
    let title: String
    let icon: String
    var active: Bool = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 5) {
                Image(systemName: icon)
                Text(title).font(.caption).multilineTextAlignment(.center)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(8)
        }
        .buttonStyle(.glass)
        .tint(active ? .red : nil)
        .workspaceCell(.tiny)
    }
}
