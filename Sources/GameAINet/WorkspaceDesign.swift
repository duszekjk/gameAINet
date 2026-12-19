import SwiftUI
#if os(macOS)
import AppKit
typealias WorkspaceImage = NSImage
#else
import UIKit
typealias WorkspaceImage = UIImage
#endif
import UniformTypeIdentifiers

private struct WorkspaceScreenshotKey: EnvironmentKey {
    static let defaultValue: WorkspaceImage? = nil
}
extension EnvironmentValues {
    var workspaceScreenshot: WorkspaceImage? {
        get { self[WorkspaceScreenshotKey.self] }
        set { self[WorkspaceScreenshotKey.self] = newValue }
    }
}

enum WorkspacePalette {
    static func color(for tab: Int) -> Color {
        switch tab {
        case 0: Color(red: 0.94, green: 0.32, blue: 0.47)
        case 1: .blue
        case 2: .teal
        case 4: .purple
        case 5: .indigo
        case 6: .mint
        default: .cyan
        }
    }
}

private struct WorkspaceAccentKey: EnvironmentKey {
    static let defaultValue: Color = .blue
}
extension EnvironmentValues {
    var workspaceAccent: Color {
        get { self[WorkspaceAccentKey.self] }
        set { self[WorkspaceAccentKey.self] = newValue }
    }
}

enum WorkspacePanelKind: Equatable {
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

private struct WorkspaceCellSpanKey: EnvironmentKey {
    static let defaultValue: WorkspaceCellSize = .small
}
private struct WorkspaceScrollFocusKey: EnvironmentKey {
    static let defaultValue: (UUID) -> Void = { _ in }
}
private struct WorkspaceCellBoundsKey: EnvironmentKey {
    static let defaultValue: CGSize? = nil
}
extension EnvironmentValues {
    var workspaceCellSpan: WorkspaceCellSize {
        get { self[WorkspaceCellSpanKey.self] }
        set { self[WorkspaceCellSpanKey.self] = newValue }
    }
    var workspaceScrollFocus: (UUID) -> Void {
        get { self[WorkspaceScrollFocusKey.self] }
        set { self[WorkspaceScrollFocusKey.self] = newValue }
    }
    var workspaceCellBounds: CGSize? {
        get { self[WorkspaceCellBoundsKey.self] }
        set { self[WorkspaceCellBoundsKey.self] = newValue }
    }
}

/// Fit content without publishing geometry changes during an AppKit layout pass.
private struct WorkspaceFittedContent<Content: View>: View {
    let bounds: CGSize
    let content: Content

    private var contentScale: CGFloat {
#if os(iOS)
        UIDevice.current.userInterfaceIdiom == .pad ? 0.8 : 1
#else
        1
#endif
    }

    var body: some View {
        let scale = contentScale
        ViewThatFits(in: .vertical) {
            content.fixedSize(horizontal: false, vertical: true)
            ScrollView(.vertical) {
                content
            }
        }
        .frame(width: bounds.width / scale, height: bounds.height / scale, alignment: .topLeading)
        .scaleEffect(scale, anchor: .topLeading)
        .frame(width: bounds.width, height: bounds.height, alignment: .topLeading)
        .clipped()
    }
}

struct WorkspacePanel<Content: View>: View {
    @Environment(\.workspaceCellBounds) private var cellBounds
    @Environment(\.workspaceCellSpan) private var cellSpan
#if os(macOS)
    @State private var presentationWindow: NSWindow?
#endif
    let title: String
    let icon: String
    var kind: WorkspacePanelKind = .settings
    var infoTopic: String? = nil
    var compact: Bool = false
    var settingsColumns: Bool = false
    var formColumns: Int? = nil
    var edgeToEdge: Bool = false
    @ViewBuilder var content: () -> Content

    private var panelContent: some View {
        VStack(alignment: .leading, spacing: 3) {
            if !title.isEmpty {
            HStack(spacing: 5) {
            Label(title, systemImage: icon)
                .font(.headline)
                .lineLimit(1)
                .minimumScaleFactor(0.6)
                .foregroundStyle(.secondary)
                if let infoTopic { EducationInfoButton(topic: infoTopic) }
#if os(macOS)
                if kind == .chart {
                    Spacer()
                    Button { presentVisualization() } label: { Image(systemName: "arrow.up.left.and.arrow.down.right") }.buttonStyle(.glass).help("Full screen")
                    Menu { Button("Export PNG…") { exportVisualization(pdf: false) }; Button("Export PDF…") { exportVisualization(pdf: true) } } label: { Image(systemName: "square.and.arrow.up") }.menuStyle(.borderlessButton).fixedSize()
                }
#endif
            }
            }
            if settingsColumns || formColumns != nil {
                WorkspaceSettingsFlow(columns: max(1, min(3, formColumns ?? (cellSpan == .large ? 3 : cellSpan == .medium ? 2 : 1))), spacing: 3) { content() }
            } else { content() }
        }
    }

#if os(macOS)
    private func presentVisualization() {
        let window = NSWindow(contentRect: NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1200, height: 800),
                              styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.title = title
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.styleMask.insert(.fullSizeContentView)
        window.contentView = NSHostingView(rootView:
            content()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .environment(\.workspaceCellBounds, nil)
                .background(Color.white)
                .ignoresSafeArea()
                .overlay(alignment: .topTrailing) {
                    Button("Close") { [weak window] in window?.close() }
                        .keyboardShortcut(.cancelAction)
                        .buttonStyle(.glass)
                        .padding(8)
                }
                .environment(\.colorScheme, .light))
        presentationWindow = window
        window.makeKeyAndOrderFront(nil)
        window.toggleFullScreen(nil)
    }

    private func exportVisualization(pdf: Bool) {
        let size = CGSize(width: 1600, height: 900)
        let renderer = ImageRenderer(content: content()
            .frame(width: size.width, height: size.height)
            .background(Color.white).environment(\.colorScheme, .light))
        let panel = NSSavePanel()
        panel.nameFieldStringValue = title + (pdf ? ".pdf" : ".png")
        panel.allowedContentTypes = [pdf ? .pdf : .png]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            if pdf {
                var bounds = CGRect(origin: .zero, size: size)
                guard let context = CGContext(url as CFURL, mediaBox: &bounds, nil) else {
                    throw CocoaError(.fileWriteUnknown)
                }
                renderer.render { _, draw in
                    context.beginPDFPage(nil)
                    draw(context)
                    context.endPDFPage()
                }
                context.closePDF()
            } else {
                renderer.scale = 2
                guard let image = renderer.cgImage,
                      let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]) else {
                    throw CocoaError(.fileWriteUnknown)
                }
                try data.write(to: url, options: .atomic)
            }
        } catch {
            let alert = NSAlert(error: error)
            alert.runModal()
        }
    }

#endif
    var body: some View {
        Group {
            if let cellBounds, edgeToEdge {
                panelContent
                    .padding(.horizontal, 4)
                    .frame(width: cellBounds.width, height: cellBounds.height, alignment: .topLeading)
            } else if let cellBounds, kind == .chart {
                panelContent
                    .padding(kind.padding)
                    .frame(width: cellBounds.width, height: cellBounds.height, alignment: .topLeading)
            } else if let cellBounds {
                WorkspaceFittedContent(
                    bounds: CGSize(width: max(1, cellBounds.width - 2 * kind.padding),
                                   height: max(1, cellBounds.height - 2 * kind.padding)),
                    content: panelContent
                )
                .padding(kind.padding)
                .frame(width: cellBounds.width, height: cellBounds.height, alignment: .topLeading)
            } else {
                panelContent
                    .padding(kind.padding)
                    .frame(maxWidth: .infinity, alignment: .topLeading)
            }
        }
        .glassEffect(in: .rect(cornerRadius: 18))
        .workspaceSearchable(title)
    }
}

private func platformImage(_ image: WorkspaceImage) -> Image {
#if os(macOS)
    Image(nsImage: image)
#else
    Image(uiImage: image)
#endif
}

struct WorkspaceBackground: View {
    private static let defaultScreenshot: WorkspaceImage? = {
#if SWIFT_PACKAGE
        let bundle = Bundle.module
#else
        let bundle = Bundle.main
#endif
        guard let url = bundle.url(forResource: "default-gameplay", withExtension: "jpg") else { return nil }
        return WorkspaceImage(contentsOfFile: url.path)
    }()

    @Environment(\.workspaceScreenshot) private var screenshot
    @Environment(\.colorScheme) private var colorScheme
    var body: some View {
        ZStack {
            (colorScheme == .dark ? Color.black : Color.white)
            if let background = screenshot ?? Self.defaultScreenshot {
                GeometryReader { proxy in
                    platformImage(background).resizable().scaledToFill().saturation(1.8)
                        .frame(width: proxy.size.width, height: proxy.size.height)
                        .clipped()
                        .overlay(Color.white.opacity(colorScheme == .dark ? 0.06 : 0.22))
                }.transition(.opacity)
            }
        }.ignoresSafeArea().allowsHitTesting(false)
    }
}

private struct WorkspaceSearchTitles: PreferenceKey {
    static let defaultValue: [String] = []
    static func reduce(value: inout [String], nextValue: () -> [String]) {
        value.append(contentsOf: nextValue())
    }
}
private struct WorkspaceSearchQueryKey: EnvironmentKey {
    static let defaultValue = ""
}
extension EnvironmentValues {
    var workspaceSearchQuery: String {
        get { self[WorkspaceSearchQueryKey.self] }
        set { self[WorkspaceSearchQueryKey.self] = newValue }
    }
}
extension View {
    func workspaceSearchable(_ title: String) -> some View {
        self.preference(key: WorkspaceSearchTitles.self, value: title.isEmpty ? [] : [title])
    }
}

struct WorkspaceSurface<Content: View>: View {
    var accent: Color = .blue
    @ViewBuilder var content: () -> Content
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    var body: some View {
        ScrollViewReader { reader in
            ScrollView {
                VStack(alignment: .leading, spacing: 16) { content() }
                    .buttonStyle(.glass)
                    .pickerStyle(.menu)
                    .controlSize(.regular)
                    .padding(18)
                    .frame(maxWidth: .infinity)
            }
            .environment(\.workspaceScrollFocus, { id in
                Task { @MainActor in
                    await Task.yield()
                    withAnimation(reduceMotion ? nil : .easeInOut(duration: 1)) { reader.scrollTo(id, anchor: .center) }
                }
            })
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

enum WorkspaceCellSize: Equatable {
    case tiny, small, medium, wide, large
    static func keyboard(count: Int) -> WorkspaceCellSize {
        count <= 3 ? .small : count <= 30 ? .medium : .large
    }
    var area: Int { columns * rows }
    var columns: Int {
        switch self { case .tiny: 1; case .small: 2; case .medium: 4; case .wide, .large: 8 }
    }
    var rows: Int {
        switch self { case .tiny, .small, .wide: 1; case .medium: 2; case .large: 4 }
    }
}

private struct WorkspaceCellSizeKey: LayoutValueKey {
    static let defaultValue: WorkspaceCellSize = .medium
}

private struct WorkspaceCellHiddenKey: LayoutValueKey {
    static let defaultValue = false
}
private struct WorkspaceScaledCell<Content: View>: View {
    let size: WorkspaceCellSize
    let content: Content
    @State private var scrollID = UUID()
    @State private var searchTitles: [String] = []
    @Environment(\.workspaceSearchQuery) private var query
    private var filteredOut: Bool {
        let term = query.trimmingCharacters(in: .whitespacesAndNewlines)
        return !term.isEmpty && !searchTitles.contains { $0.localizedCaseInsensitiveContains(term) }
    }
    @Environment(\.workspaceScrollFocus) private var focus
    var body: some View {
        GeometryReader { proxy in
            let referenceWidth = max(1, proxy.size.width)
            let referenceHeight = max(1, proxy.size.height)
            content
                .environment(\.workspaceCellBounds, CGSize(width: referenceWidth, height: referenceHeight))
                .environment(\.workspaceCellSpan, size)
                .frame(width: referenceWidth, height: referenceHeight)
                .minimumScaleFactor(0.3)
        }
        .id(scrollID)
        .onPreferenceChange(WorkspaceSearchTitles.self) { searchTitles = $0 }
        .opacity(filteredOut ? 0 : 1)
        .clipped()
        .animation(nil, value: filteredOut)
        .allowsHitTesting(!filteredOut)
        .accessibilityHidden(filteredOut)
        .layoutValue(key: WorkspaceCellHiddenKey.self, value: filteredOut)
        .layoutValue(key: WorkspaceCellSizeKey.self, value: size)
        .onChange(of: size) { _, _ in focus(scrollID) }
    }
}

extension View {
    func workspaceCell(_ size: WorkspaceCellSize) -> some View {
        WorkspaceScaledCell(size: size, content: self)
    }
}

/// Fixed square lattice. All cells share one scale; content never changes row height.
struct WorkspaceMosaic<Content: View>: View {
    var viewport: CGSize
    var spacing: CGFloat = 48
    @ViewBuilder var content: () -> Content
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @StateObject private var optimizer = MosaicOptimizer()
    var body: some View {
        WorkspaceMosaicLayout(viewport: viewport, spacing: spacing, optimizer: optimizer, revision: optimizer.revision) {
            content()
        }
        .clipped()
        // Animate only publication of a settled optimized arrangement.
        .animation(reduceMotion ? nil : .easeInOut(duration: 1.0), value: optimizer.revision)
    }
}

private struct MosaicCell: Hashable, Sendable {
    let index: Int
    let columns: Int
    let rows: Int
    var area: Int { columns * rows }
}
private struct MosaicRequest: Hashable, Sendable {
    let cells: [MosaicCell]
    let width: Int
    let height: Int
    var fixedColumns: Int? = nil
}
private struct MosaicPlacement: Sendable {
    var index: Int
    var column: Int
    var row: Int
    var width: Int
    var height: Int
}
private struct MosaicPlan: Sendable {
    let columns: Int
    let placements: [MosaicPlacement]
}

private final class MosaicOptimizer: ObservableObject {
    @Published private(set) var revision = 0
    private var plans: [MosaicRequest: MosaicPlan] = [:]
    private var pending: MosaicRequest?
    private var task: Task<Void, Never>?
    private var last: (MosaicRequest, MosaicPlan)?

    func lookup(_ request: MosaicRequest) -> MosaicPlan? {
        if let plan = plans[request] { return plan }
        if pending != request {
            pending = request
            task?.cancel()
            task = Task { @MainActor [weak self] in
                // Coalesce intermediate geometry proposals during sidebar transitions.
                do { try await Task.sleep(for: .milliseconds(333)) } catch { return }
                guard !Task.isCancelled else { return }
                let worker = Task.detached(priority: .userInitiated) {
                    MosaicPacking.optimize(request)
                }
                let result = await withTaskCancellationHandler {
                    await worker.value
                } onCancel: { worker.cancel() }
                guard !Task.isCancelled, let self, self.pending == request else { return }
                self.pending = nil
                if self.plans.count >= 24 { self.plans.removeAll() }
                self.plans[request] = result
                self.last = (request, result)
                self.revision += 1
            }
        }
        if let last, last.0.cells == request.cells, last.0.fixedColumns == request.fixedColumns { return last.1 }
        return nil
    }
    deinit { task?.cancel() }
}

private enum MosaicPacking {
    static func pack(columns: Int, cells: [MosaicCell], order: [Int], rightFirst: Bool = false, deadline: TimeInterval) -> [MosaicPlacement]? {
        var occupied: [UInt64] = []
        var result: [MosaicPlacement] = []
        for index in order {
            guard !Task.isCancelled, ProcessInfo.processInfo.systemUptime < deadline else { return nil }
            let size = cells[index]
            let span = size.columns
            let rows = size.rows
            var row = 0
            var chosenColumn: Int? = nil
            let candidates = Array(0...(columns - span))
            let scan = rightFirst ? Array(candidates.reversed()) : candidates
            let baseMask: UInt64 = span == 64 ? UInt64.max : (UInt64(1) << span) - 1
            while chosenColumn == nil {
                guard !Task.isCancelled, ProcessInfo.processInfo.systemUptime < deadline else { return nil }
                while occupied.count < row + rows { occupied.append(0) }
                for column in scan {
                    if (row..<(row + rows)).allSatisfy({ y in
                        occupied[y] & (baseMask << column) == 0
                    }) {
                        chosenColumn = column
                        break
                    }
                }
                if chosenColumn == nil { row += 1 }
            }
            let column = chosenColumn!
            for y in row..<(row + rows) {
                occupied[y] |= baseMask << column
            }
            result.append(MosaicPlacement(index: size.index, column: column, row: row, width: span, height: rows))
        }
        return result
    }

    static func optimize(_ request: MosaicRequest) -> MosaicPlan {
        let start = ProcessInfo.processInfo.systemUptime
        let deadline = start + 0.15
        let cells = request.cells
        let visible = Array(cells.indices)
        let width = CGFloat(request.width)
        guard !visible.isEmpty else { return MosaicPlan(columns: 1, placements: []) }
        let minimum = request.fixedColumns ?? (cells.map(\.columns).max() ?? 1)
        let maximum = request.fixedColumns ?? max(minimum, Int(min(64, max(1, width / (144 * 0.99)))))
        let availableHeight = max(1, CGFloat(request.height) - 110)
        let totalArea = cells.reduce(0) { $0 + $1.area }
        let originalRanks = Dictionary(uniqueKeysWithValues: visible.enumerated().map { (cells[$0.element].index, $0.offset) })
        let byArea = visible.sorted {
            let a = cells[$0].area
            let b = cells[$1].area
            return a == b ? $0 < $1 : a > b
        }
        var orders = [visible, byArea]
        // Move each wide/tall panel ahead of earlier neighbours, allowing
        // small panels to backfill holes without fixing positions by hand.
        for (position, index) in visible.enumerated() where position > 0 {
            let size = cells[index]
            guard size.columns >= 4 else { continue }
            for distance in [1, 2, 4, 8] where distance <= position {
                var order = visible
                order.remove(at: position)
                order.insert(index, at: position - distance)
                orders.append(order)
            }
        }
        var best: (Int, [MosaicPlacement], CGFloat)?
        search: for columns in (minimum...maximum).reversed() {
            let pitch = width / CGFloat(columns)
            let scale = pitch / 144
            for order in orders {
                for rightFirst in [false, true] {
                    if Task.isCancelled || ProcessInfo.processInfo.systemUptime >= deadline { break search }
                    guard let placements = pack(columns: columns, cells: cells, order: order, rightFirst: rightFirst, deadline: deadline) else { break search }
                    let rows = max(1, placements.map { $0.row + $0.height }.max() ?? 1)
                    let height = CGFloat(rows) * pitch
                    let empty = CGFloat(columns * rows - totalArea) / CGFloat(columns * rows)
                    let overflow = max(0, height / availableHeight - 1)
                    let visualOrder = placements.sorted {
                        $0.row == $1.row ? $0.column < $1.column : $0.row < $1.row
                    }
                    let displacement = visualOrder.enumerated().reduce(0) {
                        $0 + abs($1.offset - (originalRanks[$1.element.index] ?? $1.offset))
                    }
                    let orderPenalty = CGFloat(displacement) / CGFloat(max(1, visible.count * visible.count))
                    let score = overflow * 4 + height / availableHeight * 0.5
                        + empty * 1.5 + orderPenalty * 0.8
                        + max(0, scale - 1) * 2 + max(0, 0.85 - scale) * 6
                    if best == nil || score < best!.2 { best = (columns, placements, score) }
                }
            }
        }
        if let best { return MosaicPlan(columns: best.0, placements: best.1) }
        var row = 0, column = 0, shelfHeight = 0
        var placements: [MosaicPlacement] = []
        for cell in cells {
            if column + cell.columns > maximum { row += shelfHeight; column = 0; shelfHeight = 0 }
            placements.append(MosaicPlacement(index: cell.index, column: column, row: row, width: cell.columns, height: cell.rows))
            column += cell.columns
            shelfHeight = max(shelfHeight, cell.rows)
        }
        return MosaicPlan(columns: maximum, placements: placements)
    }

}

private struct WorkspaceMosaicLayout: Layout {
    var viewport: CGSize
    var spacing: CGFloat
    let optimizer: MosaicOptimizer
    let revision: Int

    private func cachedPlan(width: CGFloat, subviews: Subviews) -> (CGFloat, [MosaicPlacement]) {
        #if os(iOS)
        // Larger touch targets: use a 7:6 pitch ratio relative to desktop.
        let fixedColumns: Int? = max(1, Int(min(64, width / 168)))
        #else
        let fixedColumns: Int? = nil
        #endif
        let cells = subviews.indices.compactMap { index -> MosaicCell? in
            let view = subviews[index]
            guard !view[WorkspaceCellHiddenKey.self] else { return nil }
            let size = view[WorkspaceCellSizeKey.self]
            let columns = min(size.columns, fixedColumns ?? size.columns)
            let rows = max(1, Int((Double(size.rows) * Double(columns) / Double(size.columns)).rounded()))
            return MosaicCell(index: index, columns: columns, rows: rows)
        }
        let request = MosaicRequest(cells: cells, width: max(1, Int(min(100000, width) / 32) * 32),
            height: max(1, Int(min(100000, viewport.height.isFinite ? viewport.height : 800) / 32) * 32), fixedColumns: fixedColumns)
        if let plan = optimizer.lookup(request) {
            return (width / CGFloat(plan.columns), plan.placements)
        }
        // Linear-time shelf fallback; no candidate search on the UI thread.
        let columns = fixedColumns ?? max(cells.map(\.columns).max() ?? 1, Int(min(64, max(1, width / 144))))
        var row = 0, column = 0, shelfHeight = 0
        var placements: [MosaicPlacement] = []
        for cell in cells {
            if column + cell.columns > columns {
                row += shelfHeight
                column = 0
                shelfHeight = 0
            }
            placements.append(MosaicPlacement(index: cell.index, column: column, row: row, width: cell.columns, height: cell.rows))
            column += cell.columns
            shelfHeight = max(shelfHeight, cell.rows)
        }
        return (width / CGFloat(columns), placements)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let proposed = proposal.width ?? viewport.width
        let width = max(1, proposed.isFinite ? proposed : (viewport.width.isFinite ? viewport.width : 1152))
        let (pitch, placements) = cachedPlan(width: width, subviews: subviews)
        return CGSize(width: width, height: CGFloat(placements.map { $0.row + $0.height }.max() ?? 0) * pitch)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let (pitch, placements) = cachedPlan(width: max(1, bounds.width), subviews: subviews)
        let gap = 12.0
        for view in subviews where view[WorkspaceCellHiddenKey.self] {
            view.place(at: CGPoint(x: bounds.minX - 10000, y: bounds.minY - 10000),
                       anchor: .topLeading, proposal: ProposedViewSize(width: 0, height: 0))
        }
        for p in placements {
            let width = max(1, CGFloat(p.width) * pitch - gap)
            let height = max(1, CGFloat(p.height) * pitch - gap)
            subviews[p.index].place(
                at: CGPoint(x: bounds.minX + CGFloat(p.column)*pitch + gap/2,
                            y: bounds.minY + CGFloat(p.row)*pitch + gap/2),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: width, height: height))
        }
    }
}

private struct GridSettingsLayout: Layout {
    var expanded: Bool
    var spacing: CGFloat = 3
    private func metrics(_ width: CGFloat, _ views: Subviews) -> (Int, CGFloat, [CGFloat]) {
        let count = max(1, min(expanded ? 2 : 1, views.count, Int(min(2, max(1, width.isFinite ? (width + spacing) / (220 + spacing) : 1)))))
        let columnWidth = max(1, (width - CGFloat(count - 1) * spacing) / CGFloat(count))
        var heights = Array(repeating: CGFloat.zero, count: (views.count + count - 1) / count)
        for (index, view) in views.enumerated() {
            heights[index / count] = max(heights[index / count], view.sizeThatFits(ProposedViewSize(width: columnWidth, height: nil)).height)
        }
        return (count, columnWidth, heights)
    }
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let proposed = proposal.width ?? 280
        let width = proposed.isFinite ? max(1, proposed) : 280
        let (_, _, heights) = metrics(width, subviews)
        return CGSize(width: width, height: heights.reduce(0, +) + CGFloat(max(0, heights.count - 1)) * spacing)
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let (count, width, heights) = metrics(bounds.width, subviews)
        var y = bounds.minY
        for (index, view) in subviews.enumerated() {
            if index > 0 && index % count == 0 { y += heights[index / count - 1] + spacing }
            view.place(at: CGPoint(x: bounds.minX + CGFloat(index % count) * (width + spacing), y: y),
                       anchor: .topLeading, proposal: ProposedViewSize(width: width, height: nil))
        }
    }
}

struct WorkspaceSettingsColumns<Content: View>: View {
    var expanded: Bool
    @ViewBuilder var content: () -> Content

    var body: some View {
        GridSettingsLayout(expanded: expanded) {
            content()
        }
        .controlSize(.regular)
    }
}

struct WorkspaceAction: View {
    let title: String
    let icon: String
    var active: Bool = false
    var infoTopic: String? = nil
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 5) {
                Image(systemName: icon)
                Text(title).font(.caption).multilineTextAlignment(.center).lineLimit(2).minimumScaleFactor(0.6)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(8)
        }
        .buttonStyle(.glass)
        .tint(active ? .red : nil)
        .overlay(alignment: .topTrailing) {
            if let infoTopic { EducationInfoButton(topic: infoTopic).padding(4) }
        }
        .workspaceSearchable(title)
    }
}



struct WorkspaceSharedControlsData {
    var source: AnyView
    var approach: AnyView
    var keyboard: AnyView?
    var keyboardAction: AnyView? = nil
}
private struct WorkspaceSharedControlsKey: EnvironmentKey {
    static let defaultValue: WorkspaceSharedControlsData? = nil
}
extension EnvironmentValues {
    var workspaceSharedControls: WorkspaceSharedControlsData? {
        get { self[WorkspaceSharedControlsKey.self] }
        set { self[WorkspaceSharedControlsKey.self] = newValue }
    }
}
struct WorkspaceSharedControls: View {
    @Environment(\.workspaceSharedControls) private var controls
    var body: some View {
        if let controls {
            WorkspacePanel(title: "Capture source", icon: "macwindow") { controls.source }.workspaceCell(.small)
            WorkspacePanel(title: "Training approach", icon: "brain.head.profile") { controls.approach }.workspaceCell(.small)
            if let action = controls.keyboardAction {
                action.workspaceCell(.tiny)
            } else if let keyboard = controls.keyboard {
                WorkspacePanel(title: "Keyboard settings", icon: "keyboard") { keyboard }.workspaceCell(.small)
            }
        }
    }
}

struct WorkspaceHeading: View {
    let title: String
    let subtitle: String
    let icon: String
    var status: String? = nil
    var running = false
    var trailing: AnyView? = nil
    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 6) {
                Label(title, systemImage: icon).font(.largeTitle.bold())
                Text(subtitle).foregroundStyle(.secondary)
            }
            Spacer()
            if let status { WorkspaceStatusHint(status: status, running: running) }
            if let trailing { trailing }
        }
        .padding(14)
        .glassEffect(in: .rect(cornerRadius: 18))
    }
}

struct WorkspaceStatusHint: View {
    @Environment(\.workspaceAccent) private var accent
    let status: String
    let running: Bool
    private var okay: Bool { status == "Ready" || status.lowercased().contains("finished") || status.lowercased().contains("completed") }
    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: running ? "waveform.path" : okay ? "checkmark" : "exclamationmark.triangle")
                .font(.system(size: 24, weight: .semibold))
                .frame(minWidth: 64, minHeight: 48)
                .foregroundStyle(.white)
                .background(running || okay ? accent : Color.orange, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.white.opacity(0.25)))
            VStack(alignment: .leading, spacing: 3) {
                Text(status).font(.headline).lineLimit(2)
                Text("Training status").font(.caption).foregroundStyle(.secondary)
            }
        }.accessibilityElement(children: .combine)
    }
}

struct TrainingDirectoryRow: View {
    let title: String
    @Binding var path: String
    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title).font(.caption2).foregroundStyle(.secondary)
            HStack(spacing: 4) {
            Text(path.isEmpty ? "Not selected" : path).lineLimit(1).truncationMode(.middle).help(path)
            Spacer(minLength: 0)
#if os(macOS)
            Button {
                let panel = NSOpenPanel()
                panel.canChooseDirectories = true
                panel.canChooseFiles = false
                panel.canCreateDirectories = true
                if !path.isEmpty { panel.directoryURL = URL(fileURLWithPath: path) }
                if panel.runModal() == .OK, let url = panel.url { path = url.path }
            } label: { Image(systemName: "folder") }
            .buttonStyle(.glass).controlSize(.small).help("Choose \(title.lowercased()) directory")
#endif
            }
        }
    }
}

private struct WorkspaceSettingsFlow: Layout {
    let columns: Int
    let spacing: CGFloat

    private func arrangement(width: CGFloat, subviews: Subviews) -> (CGFloat, [CGPoint], CGFloat) {
        let count = max(1, columns)
        let columnWidth = max(1, (width - CGFloat(count - 1) * spacing) / CGFloat(count))
        let heights = subviews.map { $0.sizeThatFits(ProposedViewSize(width: columnWidth, height: nil)).height }
        let target = (heights.reduce(0, +) + CGFloat(max(0, heights.count - count)) * spacing) / CGFloat(count)
        var column = 0
        var y: CGFloat = 0
        var total: CGFloat = 0
        var points: [CGPoint] = []
        for (index, height) in heights.enumerated() {
            if column < count - 1 && y > 0 && (y + height > target && abs(y - target) < abs(y + height - target) || heights.count - index == count - column - 1) {
                column += 1
                y = 0
            }
            points.append(CGPoint(x: CGFloat(column) * (columnWidth + spacing), y: y))
            total = max(total, y + height)
            y += height + spacing
        }
        return (columnWidth, points, total)
    }
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let proposed = proposal.width ?? 280
        let width = proposed.isFinite ? max(1, proposed) : 280
        return CGSize(width: width, height: arrangement(width: width, subviews: subviews).2)
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let (width, points, _) = arrangement(width: bounds.width, subviews: subviews)
        for (index, view) in subviews.enumerated() {
            view.place(at: CGPoint(x: bounds.minX + points[index].x, y: bounds.minY + points[index].y), anchor: .topLeading, proposal: ProposedViewSize(width: width, height: nil))
        }
    }
}

/// Keep setting labels visible regardless of the platform's automatic picker style.
struct WorkspaceLabeledPicker<Selection: Hashable, Content: View>: View {
    let title: String
    @Binding var selection: Selection
    @ViewBuilder var content: () -> Content
    init(_ title: String, selection: Binding<Selection>, @ViewBuilder content: @escaping () -> Content) {
        self.title = title; self._selection = selection; self.content = content
    }
    var body: some View {
        HStack(spacing: 5) {
            Text(title).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 2)
            Picker(title, selection: $selection, content: content).pickerStyle(.menu).labelsHidden()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct WorkspaceCaptureSourcePicker: View {
    struct Option: Identifiable, Equatable {
        let id: String
        let name: String
    }
    @Binding var selection: String
    let options: [Option]
    @State private var frozenOptions: [Option] = []
    @State private var sourceSearch = ""
    @State private var showing = false
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Window or display").font(.caption).foregroundStyle(.secondary)
            Button {
                frozenOptions = options
                sourceSearch = ""
                showing = true
            } label: {
                HStack {
                    Text(options.first(where: { $0.id == selection })?.name ?? "Choose a source")
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Image(systemName: "chevron.up.chevron.down").font(.caption)
                }
            }.buttonStyle(.bordered)
            .sheet(isPresented: $showing) {
                NavigationStack {
                    List(frozenOptions.filter { sourceSearch.isEmpty || $0.name.localizedCaseInsensitiveContains(sourceSearch) }) { option in
                        Button {
                            selection = option.id
                            showing = false
                        } label: {
                            HStack {
                                Text(option.name)
                                Spacer()
                                if selection == option.id { Image(systemName: "checkmark") }
                            }
                        }.buttonStyle(.plain)
                    }
                    .navigationTitle("Window or display")
                    .searchable(text: $sourceSearch, prompt: "Search windows and displays")
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Cancel") { showing = false }
                        }
                    }
                }
                .frame(minWidth: 300, minHeight: 300)
            }
        }
    }
}
