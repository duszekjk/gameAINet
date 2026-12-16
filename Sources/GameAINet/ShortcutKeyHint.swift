import SwiftUI

struct ShortcutKeyHint: View {
    @Environment(\.workspaceAccent) private var accent
    let key: String
    let action: String

    var body: some View {
        HStack(spacing: 12) {
            Text(key)
                .font(.system(size: 24, weight: .semibold, design: .rounded))
                .padding(.horizontal, 14)
                .frame(minWidth: 64, minHeight: 48)
                .foregroundStyle(.white)
                .background(accent, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.white.opacity(0.25)))
            VStack(alignment: .leading, spacing: 3) {
                Text(action).font(.headline)
                Text("Global keyboard shortcut").font(.caption).foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
    }
}
