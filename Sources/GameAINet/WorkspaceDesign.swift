import SwiftUI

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
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 18))
    }
}

struct WorkspaceSurface<Content: View>: View {
    var accent: Color = .blue
    @ViewBuilder var content: () -> Content

    var body: some View {
        ZStack {
            LinearGradient(colors: [accent.opacity(0.13), Color(nsColor: .windowBackgroundColor), accent.opacity(0.06)], startPoint: .topLeading, endPoint: .bottomTrailing)
            ScrollView {
                VStack(alignment: .leading, spacing: 16) { content() }
                    .padding(18)
                    .frame(maxWidth: 1600)
                    .frame(maxWidth: .infinity)
            }
        }
    }
}

struct WorkspaceGlassBar<Content: View>: View {
    @ViewBuilder var content: () -> Content

    var body: some View {
        GlassEffectContainer(spacing: 12) {
            HStack(spacing: 12) { content() }
                .controlSize(.regular)
        }
        .padding(10)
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
