import Foundation
import SwiftUI
#if os(macOS)
import AppKit
#endif

struct RecordingProject: Codable, Identifiable {
    var id: String
    var name: String
    var configuration: RecorderConfiguration
    var destinationPath: String
    var lastUsed: Date
    var root: URL { URL(fileURLWithPath: id, isDirectory: true) }
    var checkpointPath: String { root.appendingPathComponent("checkpoints").path }
}

@MainActor
final class ProjectStore: ObservableObject {
    @Published private(set) var projects: [RecordingProject] = []
    @Published var selectedProjectID = "" {
        didSet { UserDefaults.standard.set(selectedProjectID, forKey: "GameAINet.folderProject.active") }
    }
    @Published var mainPath = UserDefaults.standard.string(forKey: "GameAINet.folderProject.root") ?? ProjectStore.defaultProjectsPath {
        didSet { UserDefaults.standard.set(mainPath, forKey: "GameAINet.folderProject.root") }
    }
    @Published var error = ""
    private let key = "GameAINet.folderProject.recents"
    private struct Manifest: Codable { var name: String; var configuration: RecorderConfiguration }

    private static var defaultProjectsPath: String {
        #if os(macOS)
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("GameAINet/Projects").path
        #else
        return FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("GameAINet/Projects").path
        #endif
    }

    init() {
        let recent = UserDefaults.standard.stringArray(forKey: key) ?? []
        let active = UserDefaults.standard.string(forKey: "GameAINet.folderProject.active") ?? ""
        #if os(iOS)
        mainPath = ProjectStore.defaultProjectsPath
        UserDefaults.standard.set(mainPath, forKey: "GameAINet.folderProject.root")
        let base = URL(fileURLWithPath: mainPath, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
            let folders = try FileManager.default.contentsOfDirectory(at: base, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])
            for folder in folders where FileManager.default.fileExists(atPath: folder.appendingPathComponent("project.json").path) {
                do { try load(folder, select: false) } catch { self.error = error.localizedDescription }
            }
            for path in recent.reversed() {
                let folder = base.appendingPathComponent(URL(fileURLWithPath: path).lastPathComponent)
                if FileManager.default.fileExists(atPath: folder.appendingPathComponent("project.json").path) {
                    try? load(folder, select: false)
                }
            }
            if !active.isEmpty {
                let name = URL(fileURLWithPath: active).lastPathComponent
                if let p = projects.first(where: { $0.root.lastPathComponent == name }) { selectedProjectID = p.id }
            }
        } catch { self.error = error.localizedDescription }
        #else
        for path in recent.reversed() { try? load(URL(fileURLWithPath: path), select: false) }
        if projects.contains(where: { $0.id == active }) { selectedProjectID = active }
        #endif
    }
    func project(id: String) -> RecordingProject? { projects.first { $0.id == id } }
    private func persist() { UserDefaults.standard.set(projects.map(\.id), forKey: key) }
    private func write(_ p: RecordingProject) throws {
        let data = try JSONEncoder().encode(Manifest(name: p.name, configuration: p.configuration))
        try data.write(to: p.root.appendingPathComponent("project.json"), options: .atomic)
    }
    private func load(_ url: URL, select: Bool = true) throws {
        let root = url.standardizedFileURL.resolvingSymlinksInPath()
        for folder in ["recordings", "checkpoints"] {
            var dir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: root.appendingPathComponent(folder).path, isDirectory: &dir), dir.boolValue else {
                throw NSError(domain: "GameAINet", code: 1, userInfo: [NSLocalizedDescriptionKey: "Project must contain recordings and checkpoints directories."])
            }
        }
        let manifestURL = root.appendingPathComponent("project.json")
        let manifest = FileManager.default.fileExists(atPath: manifestURL.path) ? try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL)) : Manifest(name: root.lastPathComponent, configuration: RecorderConfiguration())
        let p = RecordingProject(id: root.path, name: manifest.name, configuration: manifest.configuration, destinationPath: root.appendingPathComponent("recordings").path, lastUsed: Date())
        if !FileManager.default.fileExists(atPath: manifestURL.path) { try write(p) }
        projects.removeAll { $0.id == p.id }
        projects.insert(p, at: 0)
        if select { selectedProjectID = p.id }
        persist()
    }
    func open(_ url: URL) { do { try load(url); error = "" } catch { self.error = error.localizedDescription } }
    #if os(macOS)
    func openPanel() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false
        if panel.runModal() == .OK, let url = panel.url { open(url) }
    }
    #endif
    private func validName(_ name: String) -> Bool { !name.isEmpty && name != "." && name != ".." && !name.contains("/") && !name.contains(":") }
    func create(_ raw: String) {
        let name = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard validName(name) else { error = "Invalid project name."; return }
        #if os(iOS)
        mainPath = ProjectStore.defaultProjectsPath
        #endif
        let root = URL(fileURLWithPath: mainPath).appendingPathComponent(name)
        guard !FileManager.default.fileExists(atPath: root.path) else { error = "Project folder already exists."; return }
        do {
            for folder in ["recordings", "checkpoints/advanced", "checkpoints/simple", "checkpoints/mlp"] {
                try FileManager.default.createDirectory(at: root.appendingPathComponent(folder), withIntermediateDirectories: true)
            }
            try load(root); error = ""
        } catch { self.error = error.localizedDescription }
    }
    func rename(_ id: String, to raw: String) {
        let name = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard validName(name), var p = project(id: id) else { error = "Invalid project name."; return }
        p.name = name
        do { try write(p); if let i = projects.firstIndex(where: { $0.id == id }) { projects[i] = p }; error = "" }
        catch { self.error = error.localizedDescription }
    }
    func remove(_ id: String) {
        projects.removeAll { $0.id == id }
        if selectedProjectID == id { selectedProjectID = "" }
        persist()
    }
    func save(id: String, name: String, configuration: RecorderConfiguration, destination: URL) {
        guard var p = project(id: id) else { return }
        p.configuration = configuration
        do { try write(p); if let i = projects.firstIndex(where: { $0.id == id }) { projects[i] = p } }
        catch { self.error = error.localizedDescription }
    }
    #if os(macOS)
    func promptNew() {
        let alert = NSAlert(); alert.messageText = "New Project"; alert.addButton(withTitle: "Create"); alert.addButton(withTitle: "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24)); alert.accessoryView = field
        if alert.runModal() == .alertFirstButtonReturn { create(field.stringValue) }
    }
    #endif
}

#if os(macOS)
struct ProjectManagementView: View {
    @ObservedObject var store: ProjectStore
    @State private var selected = ""
    @State private var name = ""
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Main projects directory").font(.headline)
            HStack {
                Text(store.mainPath).textSelection(.enabled)
                Spacer()
                Button("Choose…") {
                    let p = NSOpenPanel(); p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true
                    if p.runModal() == .OK, let url = p.url { store.mainPath = url.path }
                }
            }
            List(selection: $selected) {
                ForEach(store.projects) { p in
                    VStack(alignment: .leading) { Text(p.name); Text(p.id).font(.caption).foregroundStyle(.secondary) }.tag(p.id)
                }
            }.onChange(of: selected) { _, id in name = store.project(id: id)?.name ?? "" }
            HStack {
                TextField("Project name", text: $name)
                Button("Rename") { store.rename(selected, to: name) }.disabled(selected.isEmpty)
                Button("Remove from list") { store.remove(selected); selected = "" }.disabled(selected.isEmpty)
                Button("Show in Finder") { if let p = store.project(id: selected) { NSWorkspace.shared.activateFileViewerSelecting([p.root]) } }.disabled(selected.isEmpty)
            }
            HStack { Button("New Project…") { store.promptNew() }; Button("Open Project…") { store.openPanel() } }
            Text("Removing a project from this list leaves its files intact. Renaming changes its display name, not its folder.").font(.caption)
            if !store.error.isEmpty { Text(store.error).foregroundStyle(.red) }
        }.padding().frame(minWidth: 650, minHeight: 420)
    }
}

#endif
