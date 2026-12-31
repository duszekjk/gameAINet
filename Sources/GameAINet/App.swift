import Combine
import SwiftUI
import Charts
#if os(iOS)
import UIKit
#endif
#if os(macOS)
import AppKit
#endif

@main
struct GameAINetApp: App {
    @StateObject private var recorder = Recorder()
#if os(macOS)
    @StateObject private var trainer = TrainingController()
    @StateObject private var mlp = MLPTrainingController()
    @StateObject private var player = PlayController()
    @StateObject private var benchmark = DetectorBenchmarkController()
    @StateObject private var architecture = ArchitectureGenerationController()
#endif
    @StateObject private var projects = ProjectStore()
    @StateObject private var mobileTrainer = MobileTrainingSettings()
    @StateObject private var mobileClassifier = MobileClassifierSettings()
    @StateObject private var remote = RemoteSession()
    @AppStorage("GameAINet.remote.username") private var remoteUsername = ""
    @AppStorage("GameAINet.remote.enabled") private var remoteEnabled = false
    @AppStorage("GameAINet.remote.deviceID") private var remoteDeviceID = UUID().uuidString
    @State private var remoteSettings = false
    @State private var remoteRevision: UInt64 = 0
    @State private var remoteStartingAction: String?
    @State private var remoteStartToken: UUID?
    @State private var lastStatisticsRefresh = Date.distantPast
#if os(macOS)
    @State private var remoteKeyboardKeys: [Int: Int] = [:]
    @State private var remoteKeyboardDataset = ""
    @State private var remoteKeyboardRefresh = Date.distantPast
    @State private var remoteKeyboardTask: Task<Void, Never>?
#endif
    @State private var experimentSnapshot: RemoteProtocol.Value = .array([])
    @State private var experimentSnapshotDate = Date.distantPast
    @State private var experimentSnapshotProject = ""
    @State private var lastRemotePublication = Date.distantPast
    @State private var remoteSelection: RemoteSelection? = UserDefaults.standard.data(forKey: "GameAINet.remote.lastProject").flatMap { try? JSONDecoder().decode(RemoteSelection.self, from: $0) }
    private struct RemoteSelection: Codable, Equatable { let deviceID: UUID; let projectID: String; let name: String }
    @State private var lastReconnectAttempt = Date.distantPast
    @State private var restoringRemoteProject = true
    @State private var selectedTab = 0
    @State private var searchQuery = ""
#if os(macOS)
    @State private var searchMonitor: Any?
#else
    @State private var showProjects = false
    @State private var projectName = ""
    @State private var unavailableFeature: String?
    @Environment(\.scenePhase) private var scenePhase
#endif
    @FocusState private var searchFocused: Bool
    private var searchEnabled: Bool { remoteSelection != nil || !busy }
    private var searchToolbarPlacement: ToolbarItemPlacement {
#if os(iOS)
        .topBarTrailing
#else
        .primaryAction
#endif
    }
    @State private var workspaceScreenshot: WorkspaceImage?
    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
    @AppStorage("GameAINet.simple.simultaneous") private var simultaneous = true
    @AppStorage("GameAINet.simple.includeNone") private var includeNone = true

#if os(macOS)
    init() {
        // A SwiftPM executable launched from Terminal may otherwise remain non-activating.
        NSApplication.shared.setActivationPolicy(.regular)
    }

#endif
    var body: some Scene {
        WindowGroup("GameAINet") {
            NavigationSplitView {
                List(selection: Binding<Int?>(get: { selectedTab }, set: { if let value = $0, (remoteSelection != nil || !busy) { selectTab(value) } })) {
                    Section("Workspace") {
                        Label { Text("Recording") } icon: { Image(systemName: "record.circle").foregroundStyle(WorkspacePalette.color(for: 0)) }.tag(0)
                        Label { Text("Training") } icon: { Image(systemName: "chart.xyaxis.line").foregroundStyle(WorkspacePalette.color(for: 1)) }.tag(1)
                        Label { Text("Play") } icon: { Image(systemName: "gamecontroller").foregroundStyle(WorkspacePalette.color(for: 2)) }.tag(2)
                    }
                    Section("Analysis") {
                        Label { Text("Benchmark") } icon: { Image(systemName: "speedometer").foregroundStyle(WorkspacePalette.color(for: 4)) }.tag(4)
                        Label { Text("Experiments") } icon: { Image(systemName: "chart.bar.xaxis").foregroundStyle(WorkspacePalette.color(for: 5)) }.tag(5)
                        Label { Text("AI Knowledge Base") } icon: { Image(systemName: "book").foregroundStyle(WorkspacePalette.color(for: 6)) }.tag(6)
                        Label { Text("Architecture") } icon: { Image(systemName: "point.3.connected.trianglepath.dotted").foregroundStyle(WorkspacePalette.color(for: 3)) }.tag(3)
                    }
                }
                .listStyle(.sidebar)
                .navigationSplitViewColumnWidth(min: 170, ideal: 205, max: 260)
            } detail: {
            VStack(spacing: 12) {

            if let selection = remoteSelection {
                if selectedTab == 6 {
                    EducationLibrary().frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    remoteWorkspace(selection)
                }
            } else if selectedTab == 6 {
                EducationLibrary().frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if projects.selectedProjectID.isEmpty {
                VStack(spacing: 20) {
                    Image(systemName: "gamecontroller.fill").font(.system(size: 64)).foregroundStyle(.tint)
                    Text("GameAINet").font(.largeTitle.bold())
                    Text("Record gameplay, train a model and let AI take control.").foregroundStyle(.secondary)
                    GlassEffectContainer(spacing: 16) {
                        HStack { Button("New Project…", systemImage: "plus") { newProject() }.buttonStyle(.glassProminent); Button("Open Project…", systemImage: "folder") { openProject() }.buttonStyle(.glass) }
                    }
                }
                .multilineTextAlignment(.center)
                .padding(28)
                .glassEffect(in: .rect(cornerRadius: 18))
                .padding(16)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
            Group {
                switch selectedTab {
#if os(macOS)
                case 1: TrainingView(trainer: trainer, projects: projects, mlp: mlp, selectedTab: $selectedTab)
                case 2: PlayView(player: player, trainer: trainer, projects: projects, recorder: recorder)
                case 4: DetectorBenchmarkView(dataset: trainer.dataset, output: trainer.output, python: trainer.python, confidence: mlp.confidence, busy: busy, monitor: trainer, controller: benchmark)
                case 3: ArchitectureComparisonView(trainer: trainer, mlp: mlp, controller: architecture)
                case 5: ExperimentComparisonView(output: trainer.output)
#else
                case 1: TrainingView(trainer: mobileTrainer, projects: projects, mlp: mobileClassifier, selectedTab: $selectedTab)
                case 5: ExperimentComparisonView(output: projects.project(id: projects.selectedProjectID)?.checkpointPath ?? "")
#endif
                case 6: EducationLibrary()
                default: RecorderView(recorder: recorder, projects: projects)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            }
            .environment(\.workspaceSharedControls, [1, 2, 4].contains(selectedTab) && (remoteSelection == nil ? Self.localSupportsSharedControls : activeRemoteBindings.hostPlatform == .mac) ? WorkspaceSharedControlsData(
                source: AnyView(WorkspaceSettingsColumns(expanded: false) {
                    WorkspaceLabeledPicker("Area", selection: activeRemoteBindings.binding($recorder.configuration.area, field: "record.area", decode: { value in
                        guard case .text(let raw) = value else { return nil }
                        return CaptureArea.allCases.first { $0.rawValue == raw }
                    }, encode: { .text($0.rawValue) })) {
                        ForEach(CaptureArea.allCases) { Text($0.rawValue).tag($0) }
                    }
                    HStack {
if activeRemoteBindings.isRemote {
    WorkspaceCaptureSourcePicker(selection: Binding<String>(
        get: { activeRemoteBindings.string("record.target", fallback: "") },
        set: { value in activeRemoteBindings.action("record.target", arguments: ["value": .text(value)]) {} }),
        options: activeRemoteBindings.objects("record.targets").compactMap { item in
            guard case .text(let id)? = item["id"], case .text(let name)? = item["name"] else { return nil }
            return WorkspaceCaptureSourcePicker.Option(id: id, name: name)
        })
    Button { activeRemoteBindings.action("record.refreshTargets") {} } label: { Image(systemName: "arrow.clockwise") }.buttonStyle(.glass).help("Refresh sources")
} else {
#if os(macOS)
    WorkspaceCaptureSourcePicker(selection: $recorder.selectedTargetID, options: recorder.availableTargets.map { .init(id: $0.id, name: $0.name) })
    Button { Task { await recorder.refreshTargets() } } label: { Image(systemName: "arrow.clockwise") }.buttonStyle(.glass).help("Refresh sources")
#endif
}
}
                }.disabled(editableProjectBusy)),
                approach: AnyView(VStack(alignment: .leading, spacing: 3) {
                    WorkspaceLabeledPicker("Training approach", selection: activeRemoteBindings.trainingMode($modelMode)) {
                    Text("Advanced Vision").tag("vision")
                    Text("Simple Vision").tag("simple")
                    Text("YOLO + MLP").tag("mlp")
                }.pickerStyle(.menu).disabled(editableProjectBusy)
                    if selectedTab == 1 {
                        if activeRemoteBindings.isRemote {
                            TrainingRunModePicker(resume: Binding(
                                get: { activeRemoteBindings.bool("training.resume", fallback: false) },
                                set: { value in activeRemoteBindings.set("training.resume", .bool(value)) {} }),
                                output: "", folder: "", remoteCheckpointExists: activeRemoteBindings.bool("training.resumeAvailable", fallback: false))
                                .disabled(editableProjectBusy)
                        } else {
#if os(macOS)
                            TrainingRunModePicker(resume: $trainer.resumeTraining, output: trainer.output, folder: modelMode == "vision" ? "advanced" : modelMode)
                                .disabled(editableProjectBusy)
#endif
                        }
                    }
                }),
                keyboard: selectedTab == 4 ? nil : AnyView(VStack(alignment: .leading, spacing: 6) {
                    Toggle("Allow simultaneous keys", isOn: activeRemoteBindings.isRemote ? activeRemoteBindings.toggle($simultaneous, field: activeRemoteBindings.string("training.mode", fallback: modelMode) == "simple" ? "training.simple.simultaneous" : "training.mlp.mlpSimultaneous") : $simultaneous)
                    Toggle("Include no-key class", isOn: activeRemoteBindings.isRemote ? activeRemoteBindings.toggle($includeNone, field: "training.simple.includeNone") : $includeNone)
                }.disabled(editableProjectBusy).help("Use the same keyboard settings as the trained checkpoint during playback.")),
                keyboardAction: !activeRemoteBindings.isRemote && simultaneous && selectedTab != 4 ? AnyView(WorkspaceAction(title: "Simultaneous keys", icon: "checkmark.circle.fill") { simultaneous = false }.disabled(busy)) : nil
            ) : nil)
            .background { WorkspaceBackground() }
            .environment(\.workspaceScreenshot, workspaceScreenshot)
            .environment(\.workspaceSearchQuery, searchEnabled ? searchQuery : "")
            .toolbar {
#if os(iOS)
                ToolbarItem(placement: .topBarLeading) {
                    Button { showProjects = true } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "folder")
                            Text(remoteSelection?.name ?? projects.project(id: projects.selectedProjectID)?.name ?? "Projects")
                                .lineLimit(1)
                        }
                        .font(.title3.bold())
                        .foregroundStyle(.primary)
                        .fixedSize(horizontal: true, vertical: false)
                    }.tint(.primary).disabled(busy)
                }
#else
                ToolbarItem(placement: .navigation) {
                    Menu {
                        Button("New Project…") { projects.promptNew() }
                        Button("Open Project…") { projects.openPanel() }
                        ForEach(projects.projects) { p in
                            Button(p.name) { remoteSelection = nil; projects.open(p.root) }
                        }
                        ForEach(remote.devices) { device in
                            Section(device.name) {
                                ForEach(device.projects) { project in
                                    Button(project.name) { selectRemote(device, project) }
                                }
                            }
                        }
                        Divider()
                        Button("Remote Control Settings…") { remoteSettings = true }
                        Button("Close Project") { if remoteSelection != nil { remoteSelection = nil } else { projects.selectedProjectID = "" } }
                        Button("Project Management…") { openManagement() }
                    } label: {
                        Label(remoteSelection?.name ?? projects.project(id: projects.selectedProjectID)?.name ?? "Projects", systemImage: "folder")
                            .labelStyle(.titleAndIcon)
                            .font(.title3.bold())
                            .foregroundStyle(.primary)
                    }.tint(.primary).disabled(busy)
                }
#endif
                ToolbarItem(placement: searchToolbarPlacement) {
                    HStack(spacing: 5) {
                        Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                        TextField("Search current view", text: $searchQuery)
                            .textFieldStyle(.plain)
                            .focused($searchFocused)
                            .frame(width: 180)
                        if !searchQuery.isEmpty {
                            Button { searchQuery = "" } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.borderless)
                        }
                    }.disabled(!searchEnabled)
                }
            }
            .onChange(of: selectedTab) { searchQuery = ""; searchFocused = false }
            .onChange(of: searchEnabled) { if !searchEnabled { searchQuery = ""; searchFocused = false } }
#if os(macOS)
            .onAppear { installSearchMonitor() }
            .onDisappear { if let searchMonitor { NSEvent.removeMonitor(searchMonitor) }; searchMonitor = nil }
            .task(id: projects.selectedProjectID) {
                let root = projects.project(id: projects.selectedProjectID)?.destinationPath
                let latest = await Task.detached(priority: .utility) { Self.randomRecentScreenshot(in: root) }.value
                guard !Task.isCancelled else { return }
                withAnimation(.smooth(duration: 0.4)) { workspaceScreenshot = latest.flatMap { NSImage(contentsOf: $0) } }
            }
#endif
            .tint(WorkspacePalette.color(for: selectedTab))
            .environment(\.workspaceAccent, WorkspacePalette.color(for: selectedTab))
#if os(macOS)
            .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
#endif
            }
            // Reserve the full-size 8 × 4 lattice, workspace padding, detail padding,
            // maximum sidebar width and space for the split divider/header.
#if os(macOS)
            .frame(minWidth: 8 * 144 + 2 * 18 + 2 * 12 + 260 + 8,
                   minHeight: 4 * 144 + 2 * 18 + 2 * 12 + 110)
#endif
            .task { await recorder.refreshTargets() }
            .task(id: "\(remoteEnabled):\(remoteUsername)") { configureRemote() }
            .onReceive(projects.$projects) { _ in
                DispatchQueue.main.async { publishRemoteCatalog() }
            }
            .onChange(of: remoteSelection) { _, selection in
                UserDefaults.standard.set(selection.flatMap { try? JSONEncoder().encode($0) }, forKey: "GameAINet.remote.lastProject")
                lastReconnectAttempt = .distantPast
            }
            .onChange(of: projects.selectedProjectID) { publishRemoteCatalog(); publishRemoteState() }
            .onReceive(Timer.publish(every: 0.25, on: .main, in: .common).autoconnect()) { _ in
                if Date().timeIntervalSince(lastStatisticsRefresh) >= 1 {
                    lastStatisticsRefresh = Date()
                    recorder.refreshStatistics()
                }
#if os(macOS)
                refreshRemoteKeyboard()
#endif
                reconnectLastRemoteProject()
                publishRemoteState()
            }
#if os(macOS)
            .onReceive(player.objectWillChange.throttle(for: .milliseconds(200), scheduler: RunLoop.main, latest: true)) { _ in
                DispatchQueue.main.async { publishRemoteState() }
            }
#endif
            .onReceive(mobileTrainer.objectWillChange) { _ in
                DispatchQueue.main.async { publishRemoteState() }
            }
            .onReceive(mobileClassifier.objectWillChange) { _ in
                DispatchQueue.main.async { publishRemoteState() }
            }
            .onChange(of: modelMode) { publishRemoteState() }
            .onReceive(recorder.objectWillChange) { _ in
                DispatchQueue.main.async { publishRemoteState() }
            }
            .sheet(isPresented: $remoteSettings) {
                VStack(alignment: .leading, spacing: 16) {
                    Text("Remote Control").font(.title2.bold())
                    Toggle("Enable remote control", isOn: $remoteEnabled)
                    TextField("Username", text: $remoteUsername)
                    Text("Use only on a trusted network. Connections are encrypted, but username matching does not authenticate peers.")
                        .font(.caption).foregroundStyle(.secondary)
                    if let error = remote.lastError { Text(error).foregroundStyle(.secondary) }
                    Button("Done") { remoteSettings = false }
                }.padding().frame(minWidth: 300)
            }
            .onChange(of: recorder.configuration.area) {  Task { await recorder.refreshTargets() } }
#if os(macOS)
            .onChange(of: recorder.selectedTargetID) { _, id in player.selectedTargetID = id }
#endif
            .onChange(of: recorder.configuration) { _, config in
                if let p = projects.project(id: projects.selectedProjectID) { projects.save(id: p.id, name: p.name, configuration: config, destination: URL(fileURLWithPath: p.destinationPath)) }
            }
            .onChange(of: projects.selectedProjectID) {  applyProject() }
            .onAppear { applyProject() }
#if os(macOS)
            .onAppear {
                NSApplication.shared.setActivationPolicy(.regular)
                NSApplication.shared.activate(ignoringOtherApps: true)
            }
            .background(WindowCloseObserver {
                trainer.stopForWindowClose()
                mlp.stopForWindowClose()
                Task { await player.stop() }
            })
#else
            .sheet(isPresented: $showProjects) {
                NavigationStack {
                    List {
                        Section("New project") {
                            TextField("Project name", text: $projectName)
                            Button("Create", systemImage: "plus") {
                                projects.create(projectName)
                                if projects.error.isEmpty { projectName = ""; showProjects = false }
                            }.disabled(projectName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                        Section("Existing projects") {
                            ForEach(projects.projects) { p in
                                Button {
                                    remoteSelection = nil
                                    projects.open(p.root)
                                    if projects.error.isEmpty { showProjects = false }
                                } label: {
                                    HStack {
                                        Text(p.name)
                                        Spacer()
                                        if p.id == projects.selectedProjectID { Image(systemName: "checkmark") }
                                    }
                                }
                            }
                            if projects.projects.isEmpty { Text("No projects found").foregroundStyle(.secondary) }
                        }
                        ForEach(remote.devices) { device in
                            Section(device.name) {
                                ForEach(device.projects) { project in
                                    Button(project.name) { selectRemote(device, project) }
                                }
                            }
                        }
                        Section("Remote control") {
                            Toggle("Enable remote control", isOn: $remoteEnabled)
                            TextField("Username", text: $remoteUsername)
                            if let error = remote.lastError { Text(error).foregroundStyle(.secondary) }
                        }
                        if !projects.error.isEmpty {
                            Section("Project error") { Text(projects.error).foregroundStyle(.red).textSelection(.enabled) }
                        }
                        Section {
                            Button("Close current project") { projects.selectedProjectID = ""; showProjects = false }
                                .disabled(projects.selectedProjectID.isEmpty)
                        }
                    }
                    .navigationTitle("Projects")
                    .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Done") { showProjects = false } } }
                }
            }
            .alert("Unavailable", isPresented: Binding(get: { unavailableFeature != nil }, set: { if !$0 { unavailableFeature = nil } })) {
                Button("OK") { unavailableFeature = nil }
            } message: { Text(unavailableFeature ?? "") }
            .onChange(of: scenePhase) { _, phase in if phase == .background { Task { await recorder.stop() } } }
#endif
        }
#if os(macOS)
        .windowResizability(.contentSize)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Project…") { projects.promptNew() }.keyboardShortcut("n").disabled(busy)
                Button("Open Project…") { projects.openPanel() }.keyboardShortcut("o").disabled(busy)
                Menu("Open Recent") {
                    ForEach(projects.projects) { p in Button(p.name) { remoteSelection = nil; projects.open(p.root) } }
                }.disabled(busy)
                Button("Close Project") { projects.selectedProjectID = "" }.disabled(busy)
                Divider()
                Button("Project Management…") { openManagement() }.disabled(busy)
            }
        }
#endif
    }

    private func reconnectLastRemoteProject() {
        guard restoringRemoteProject, remoteEnabled, let selection = remoteSelection,
              let device = remote.devices.first(where: { $0.id == selection.deviceID }) else { return }
        if device.activeProjectID == selection.projectID {
            if remote.snapshots[selection.deviceID]?.projectID == selection.projectID { restoringRemoteProject = false }
            return
        }
        guard device.projects.contains(where: { $0.id == selection.projectID }),
              Date().timeIntervalSince(lastReconnectAttempt) >= 5 else { return }
        lastReconnectAttempt = Date()
        remote.send(deviceID: selection.deviceID, projectID: selection.projectID, action: "open", open: true)
    }

    private func selectRemote(_ device: RemoteProtocol.Device, _ project: RemoteProtocol.Project) {
        guard remote.send(deviceID: device.id, projectID: project.id, action: "open", open: true) != nil else { return }
        restoringRemoteProject = false
        remoteSelection = .init(deviceID: device.id, projectID: project.id, name: project.name)
#if os(iOS)
        showProjects = false
#endif
    }

    private struct RemoteCaptureOption: Identifiable {
        let id: String
        let name: String
    }
    private static var localSupportsSharedControls: Bool {
#if os(macOS)
        true
#else
        false
#endif
    }

    private var activeRemoteBindings: ProjectSessionBindings {
        guard let selection = remoteSelection else { return .local }
        return ProjectSessionBindings(
            remoteState: { remote.snapshots[selection.deviceID].flatMap { $0.projectID == selection.projectID ? $0 : nil } },
            remoteAction: { action, arguments in
                remote.send(deviceID: selection.deviceID, projectID: selection.projectID, action: action, arguments: arguments)
            }, hostPlatform: remote.devices.first { $0.id == selection.deviceID }?.presentationPlatform,
            snapshotRevision: remote.snapshots[selection.deviceID]?.revision ?? 0)
    }
    private var editableProjectBusy: Bool { remoteSelection == nil ? busy : activeRemoteBindings.bool("host.busy", fallback: true) }

    private func remoteWorkspace(_ selection: RemoteSelection) -> some View {
        let device = remote.devices.first { $0.id == selection.deviceID }
        let state = remote.snapshots[selection.deviceID]
        let ready = device?.activeProjectID == selection.projectID && state?.projectID == selection.projectID
        let bindings = activeRemoteBindings
        return Group { VStack(alignment: .leading, spacing: 12) {
            if device == nil {
                Text("Reconnecting to " + selection.name + "…").foregroundStyle(.secondary)
                Button("Close Project") { remoteSelection = nil }
            } else if !ready {
                Text("Waiting for host project…").foregroundStyle(.secondary)
                if device?.activeProjectID != selection.projectID {
                    Button("Open project on host") { remote.send(deviceID: selection.deviceID, projectID: selection.projectID, action: "open", open: true) }
                }
            } else if selectedTab == 0 {
                RecorderView(recorder: recorder, session: bindings, projects: projects)
                .id(selection.deviceID.uuidString + selection.projectID)

            } else if selectedTab == 1 {
#if os(macOS)
                TrainingView(trainer: trainer, session: bindings, projects: projects, mlp: mlp, selectedTab: $selectedTab)
                    .id(selection.deviceID.uuidString + selection.projectID)
#else
                TrainingView(trainer: mobileTrainer, session: bindings, projects: projects, mlp: mobileClassifier, selectedTab: $selectedTab)
                    .id(selection.deviceID.uuidString + selection.projectID)
#endif
            } else if selectedTab == 2, device?.presentationPlatform == .mac {
#if os(macOS)
                PlayView(player: player, trainer: trainer, projects: projects, recorder: recorder, session: bindings)
                    .id(selection.deviceID.uuidString + selection.projectID)
#else
                PlayView(session: bindings).id(selection.deviceID.uuidString + selection.projectID)
#endif
            } else if selectedTab == 4, device?.presentationPlatform == .mac {
#if os(macOS)
                DetectorBenchmarkView(dataset: trainer.dataset, output: trainer.output, python: trainer.python, confidence: mlp.confidence, busy: busy, monitor: trainer, controller: benchmark, session: bindings)
                    .id(selection.deviceID.uuidString + selection.projectID)
#else
                DetectorBenchmarkView(session: bindings).id(selection.deviceID.uuidString + selection.projectID)
#endif
            } else if selectedTab == 3, device?.presentationPlatform == .mac {
#if os(macOS)
                ArchitectureComparisonView(trainer: trainer, mlp: mlp, controller: architecture, session: bindings)
                    .id(selection.deviceID.uuidString + selection.projectID)
#else
                ArchitectureComparisonView(session: bindings).id(selection.deviceID.uuidString + selection.projectID)
#endif
            } else if selectedTab == 5, ready {
                ExperimentComparisonView(output: "", session: bindings)
            } else {
                Text("This feature is not available on the selected host.").foregroundStyle(.secondary)
            }
            if let error = remote.lastError { Text(error).foregroundStyle(.red) }
        }.frame(maxWidth: .infinity, alignment: .leading) }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func remoteCatalog() -> RemoteProtocol.Device {
        let id = UUID(uuidString: remoteDeviceID) ?? UUID()
#if os(macOS)
        let name = Host.current().localizedName ?? "Mac"
        let platform: RemoteProtocol.PresentationPlatform = .mac
#else
        let name = UIDevice.current.name
        let platform: RemoteProtocol.PresentationPlatform = UIDevice.current.userInterfaceIdiom == .pad ? .iPad : .iPhone
#endif
        return .init(id: id, name: name,
                     username: remoteUsername.trimmingCharacters(in: .whitespacesAndNewlines),
                     projects: projects.projects.map { .init(id: $0.id, name: $0.name) },
                     activeProjectID: projects.selectedProjectID.isEmpty ? nil : projects.selectedProjectID,
                     presentationPlatform: platform)
    }

    private func projectSettings() -> ProjectSettingRegistry {
        var registry = ProjectSettingRegistry()
        func flag(_ key: String, _ binding: Binding<Bool>) {
            registry.register(key, binding: binding, decode: { if case .bool(let v) = $0 { return v }; return nil }, encode: { .bool($0) })
        }
        flag("record.keyboard", $recorder.configuration.captureKeyboard)
        flag("record.mouseMovement", $recorder.configuration.captureMouseMovement)
        flag("record.mouseButtons", $recorder.configuration.captureMouseButtons)
        flag("record.scroll", $recorder.configuration.captureScroll)
        flag("record.audio", $recorder.configuration.captureGameAudio)
        func choice<T: RawRepresentable>(_ key: String, _ binding: Binding<T>, _ choices: [T]) where T.RawValue == String, T: Equatable {
            registry.register(key, binding: binding, decode: { value in
                guard case .text(let raw) = value else { return nil }
                return choices.first { $0.rawValue == raw }
            }, encode: { .text($0.rawValue) })
        }
        func fraction(_ key: String, _ binding: Binding<Double>, _ bounds: ClosedRange<Double>) {
            registry.register(key, binding: binding,
                              decode: { if case .number(let v) = $0 { return v }; return nil },
                              encode: { .number($0) },
                              validate: { $0.isFinite && bounds.contains($0) })
        }
        choice("record.area", $recorder.configuration.area, CaptureArea.allCases)
        choice("record.aspectRatio", Binding(get: { recorder.configuration.centerAspectRatio ?? .widescreen },
            set: { recorder.configuration.centerAspectRatio = $0 }), CenterAspectRatio.allCases)
        fraction("record.centerFraction", $recorder.configuration.centerFraction, 0.1...1)
        fraction("record.customWidth", Binding(get: { recorder.configuration.centerCustomWidth ?? 16 },
            set: { recorder.configuration.centerCustomWidth = $0 }), 0.01...10000)
        fraction("record.customHeight", Binding(get: { recorder.configuration.centerCustomHeight ?? 9 },
            set: { recorder.configuration.centerCustomHeight = $0 }), 0.01...10000)
        choice("record.outputSize", $recorder.configuration.outputSize, OutputSize.allCases)
        choice("record.resolutionPreset", $recorder.configuration.resolutionPreset, ResolutionPreset.allCases)
        choice("record.imageEncoding", $recorder.configuration.imageEncoding, ImageEncoding.allCases)
        fraction("record.jpegQuality", $recorder.configuration.jpegQuality, 0.3...1)
#if os(macOS)
        registry.register("record.parallelStreams",
                          binding: Binding(get: { recorder.configuration.parallelRecordingStreams ?? 1 },
                                           set: { recorder.configuration.parallelRecordingStreams = $0 }),
                          decode: { if case .integer(let n) = $0 { return n }; return nil },
                          encode: { .integer($0) }, validate: { (1...10).contains($0) })
#endif
        registry.register("record.fps", binding: $recorder.configuration.framesPerSecond,
                          decode: { if case .number(let v) = $0 { return v }; return nil },
                          encode: { .number($0) }, validate: { RecorderConfiguration.frameRateOptions.contains($0) })
#if os(macOS)
        func integer(_ key: String, _ binding: Binding<Int>, _ range: ClosedRange<Int>) {
            registry.register(key, binding: binding, decode: { if case .integer(let v) = $0 { return v }; return nil }, encode: { .integer($0) }, validate: { range.contains($0) })
        }
        func rate(_ key: String, _ binding: Binding<Double>) {
            registry.register(key, binding: binding, decode: { if case .number(let v) = $0 { return v }; return nil }, encode: { .number($0) }, validate: { $0.isFinite && $0 > 0 && $0 <= 1 })
        }
        integer("training.epochs", $trainer.epochs, 1...100000)
        integer("training.batchSize", $trainer.batchSize, 1...4096)
        rate("training.learningRate", $trainer.learningRate)
        integer("training.simple.epochs", $mlp.simpleEpochs, 1...100000)
        integer("training.simple.batch", $mlp.simpleBatch, 1...4096)
        rate("training.simple.learningRate", $mlp.simpleLR)
        integer("training.mlp.epochs", $mlp.epochs, 1...100000)
        integer("training.mlp.batch", $mlp.batch, 1...4096)
        rate("training.mlp.learningRate", $mlp.learningRate)
        flag("training.resume", $trainer.resumeTraining)
        flag("training.simple.balance", $mlp.simpleBalance)
        flag("training.simple.includeNone", $mlp.simpleIncludeNone)
        integer("benchmark.fineTuneCount", $benchmark.fineTuneCount, 500...10000)
        flag("training.simple.simultaneous", $mlp.simpleSimultaneous)
        registry.register("training.simple.keys", binding: Binding(get: { mlp.selectedSimpleKeys }, set: { mlp.simpleSelectionDataset = trainer.dataset; mlp.selectedSimpleKeys = $0 }),
            decode: { value -> Set<Int>?? in
                if case .null = value { return .some(nil) }
                guard case .array(let items) = value else { return nil }
                let keys = items.compactMap { item -> Int? in if case .integer(let k) = item, (0...255).contains(k) { return k }; return nil }
                guard keys.count == items.count else { return nil }
                return .some(Set(keys))
            }, encode: { keys in keys.map { .array($0.sorted().map { .integer($0) }) } ?? .null })
        registry.register("training.advanced.keys", binding: Binding(get: { trainer.selectedAdvancedKeys }, set: { trainer.advancedSelectionDataset = trainer.dataset; trainer.selectedAdvancedKeys = $0 }),
            decode: { value -> Set<Int>?? in
                if case .null = value { return .some(nil) }
                guard case .array(let items) = value else { return nil }
                let keys = items.compactMap { item -> Int? in if case .integer(let k) = item, (0...255).contains(k) { return k }; return nil }
                guard keys.count == items.count else { return nil }
                return .some(Set(keys))
            }, encode: { keys in keys.map { .array($0.sorted().map { .integer($0) }) } ?? .null })
        registry.register("training.mlp.keys", binding: $mlp.keys,
            decode: { if case .text(let v) = $0 { return v }; return nil }, encode: { .text($0) },
            validate: { value in
                let parts = value.split(separator: ",")
                return !parts.isEmpty && parts.count <= 256 && parts.allSatisfy { Int($0.trimmingCharacters(in: .whitespaces)).map { (0...255).contains($0) } ?? false }
            })

        func allowedText(_ key: String, _ binding: Binding<String>, _ values: [String]) {
            registry.register(key, binding: binding, decode: { if case .text(let v) = $0 { return v }; return nil }, encode: { .text($0) }, validate: { values.contains($0) })
        }
        allowedText("training.backbone", $trainer.backbone, ["mobilenet","mobilenet_large","resnet18","resnet34","resnet50","resnet101","efficientnet","efficientnet_b2","efficientnet_b3","efficientnet_b4"])
        allowedText("training.initializationMode", $trainer.initializationMode, ["random","imagenet","core","full"])
        allowedText("training.mouseMode", $trainer.mouseMode, ["auto","cursor","raw"])
        allowedText("training.lossMode", $trainer.lossMode, ["mse","mae","composite"])
        allowedText("training.qualityMetric", $trainer.qualityMetric, ["mse","weighted"])
        allowedText("training.simple.backbone", $mlp.simpleBackbone, ["mobilenet","mobilenet_large","resnet18","resnet34","resnet50","resnet101","efficientnet","efficientnet_b2","efficientnet_b3","efficientnet_b4"])
        allowedText("training.mlp.detector", $mlp.detector, ["yolo26roadft","yolo26road","yolopv2","pidnet","bdd11n","bdd11s","carla11s","yolo11n","yolo11s","yolov8n","yolov8s","yolo26n","custom"])
        // Paths refer to files on the host. Remote clients never upload or read these files.
        for (field, binding) in [("training.initializationCheckpoint", $trainer.initializationCheckpoint),
                                 ("training.mlp.customWeights", $mlp.customWeights)] {
            registry.register(field, binding: binding,
                decode: { if case .text(let value) = $0 { return value }; return nil },
                encode: { .text($0) },
                validate: { $0.utf8.count <= 4096 && !$0.contains("\0") })
        }
        flag("play.automaticHumanOverride", $player.automaticHumanOverride)
        flag("play.speedLimiterEnabled", $player.speedLimiterEnabled)
        flag("play.recoveryEnabled", $player.recoveryEnabled)
        flag("play.unlimitedInferenceFPS", $player.unlimitedInferenceFPS)
        flag("play.dynamicThresholdEnabled", $player.dynamicThresholdEnabled)
        fraction("play.speedLimit", $player.speedLimit, 5...400)
        fraction("play.recoveryWait", $player.recoveryWait, 1...300)
        fraction("play.recoveryPulse", $player.recoveryPulse, 0.1...5)
        fraction("play.keyConfidenceThreshold", $player.keyConfidenceThreshold, 0.5...0.99)
        integer("play.accelerationKey", $player.accelerationKey, 0...255)
        integer("play.brakeKey", $player.brakeKey, 0...255)
        registry.register("training.mlp.hidden", binding: $mlp.hidden, decode: { if case .text(let v) = $0 { return v }; return nil }, encode: { .text($0) }, validate: { value in let widths = value.split(separator: ","); return !widths.isEmpty && widths.count <= 16 && widths.allSatisfy { Int($0.trimmingCharacters(in: .whitespaces)).map { (1...65536).contains($0) } ?? false } })
        flag("training.predictFutureFrames", $trainer.predictFutureFrames)
        flag("training.colorAugmentation", $trainer.colorAugmentation)
        fraction("training.futureDiversityWeight", $trainer.futureDiversityWeight, 0...100)
        fraction("training.futureDiversityThreshold", $trainer.futureDiversityThreshold, 0...1)
        fraction("training.mouseLossScale", $trainer.mouseLossScale, 0...100000)
        fraction("training.actionLossScale", $trainer.actionLossScale, 0...100000)
        fraction("training.currentFrameDropout", $trainer.currentFrameDropout, 0...1)
        fraction("training.controlHistoryDropout", $trainer.controlHistoryDropout, 0...1)
        fraction("training.brightnessAugmentation", $trainer.brightnessAugmentation, 0...1)
        fraction("training.contrastAugmentation", $trainer.contrastAugmentation, 0...1)
        fraction("training.saturationAugmentation", $trainer.saturationAugmentation, 0...1)
        fraction("training.sharpnessAugmentation", $trainer.sharpnessAugmentation, 0...1)
        fraction("training.hueAugmentation", $trainer.hueAugmentation, 0...1)
        fraction("training.flipProbability", $trainer.flipProbability, 0...1)
        fraction("training.qualityTarget", $trainer.qualityTarget, 0...100000)
        fraction("training.stateClip", $trainer.stateClip, 0.000001...10000)
        fraction("training.totalCacheGiB", $trainer.totalCacheGiB, 0...TrainingController.maximumCacheGiB)
        fraction("training.validationCacheGiB", $trainer.validationCacheGiB, 0...TrainingController.maximumCacheGiB)
        integer("training.futureDiversityPixels", $trainer.futureDiversityPixels, 1...65536)
        integer("training.fusionWidth", $trainer.fusionWidth, 1...65536)
        integer("training.actionWidth", $trainer.actionWidth, 1...65536)
        integer("training.summaryWidth", $trainer.summaryWidth, 1...65536)
        integer("training.prefetchWorkers", $trainer.prefetchWorkers, 0...256)
        integer("training.prefetchSteps", $trainer.prefetchSteps, 1...1024)
        integer("training.videoStreams", $trainer.videoStreams, 1...256)
        integer("training.tbpttFrames", $trainer.tbpttFrames, 1...1024)
        integer("training.profileSteps", $trainer.profileSteps, 0...64)
        integer("training.sequenceLength", $trainer.sequenceLength, 2...32)
        flag("training.simple.simplePretrained", $mlp.simplePretrained)
        flag("training.simple.simpleFreeze", $mlp.simpleFreeze)
        integer("training.simple.simpleBalanceTop", $mlp.simpleBalanceTop, 1...256)
        flag("training.mlp.mlpSimultaneous", $mlp.mlpSimultaneous)
        fraction("training.mlp.confidence", $mlp.confidence, 0...1)
        fraction("training.mlp.dropout", $mlp.dropout, 0...1)
        integer("training.mlp.detectionWorkers", $mlp.detectionWorkers, 1...256)
        integer("training.mlp.detectionBatch", $mlp.detectionBatch, 1...4096)
        func validKeys(_ text: String) -> Bool {
            let keys = text.split(separator: ",")
            return !keys.isEmpty && keys.count <= 16 && keys.allSatisfy {
                Int($0.trimmingCharacters(in: .whitespaces)).map { (0...255).contains($0) } ?? false
            }
        }
        for (field, binding) in [("training.flipLeft", $trainer.flipLeft),
                                 ("training.flipRight", $trainer.flipRight)] {
            registry.register(field, binding: binding, decode: { if case .text(let value) = $0 { return value }; return nil }, encode: { .text($0) }, validate: validKeys)
        }
#else
        func mobileInteger(_ key: String, _ binding: Binding<Int>, _ range: ClosedRange<Int>) {
            registry.register(key, binding: binding, decode: { if case .integer(let value) = $0 { return value }; return nil }, encode: { .integer($0) }, validate: { range.contains($0) })
        }
        func mobileNumber(_ key: String, _ binding: Binding<Double>, _ range: ClosedRange<Double>) {
            registry.register(key, binding: binding, decode: { if case .number(let value) = $0 { return value }; return nil }, encode: { .number($0) }, validate: { $0.isFinite && range.contains($0) })
        }
        func mobileText(_ key: String, _ binding: Binding<String>, _ choices: Set<String>) {
            registry.register(key, binding: binding, decode: { if case .text(let value) = $0 { return value }; return nil }, encode: { .text($0) }, validate: { choices.contains($0) })
        }
        flag("training.resume", $mobileTrainer.resumeTraining)
        flag("training.colorAugmentation", $mobileTrainer.colorAugmentation)
        flag("training.predictFutureFrames", $mobileTrainer.predictFutureFrames)
        flag("training.simple.simplePretrained", $mobileClassifier.simplePretrained)
        flag("training.simple.simpleFreeze", $mobileClassifier.simpleFreeze)
        flag("training.simple.balance", $mobileClassifier.simpleBalance)
        mobileInteger("training.epochs", $mobileTrainer.epochs, 1...100000)
        mobileInteger("training.batchSize", $mobileTrainer.batchSize, 1...4096)
        mobileInteger("training.videoStreams", $mobileTrainer.videoStreams, 1...256)
        mobileInteger("training.tbpttFrames", $mobileTrainer.tbpttFrames, 1...1024)
        mobileInteger("training.fusionWidth", $mobileTrainer.fusionWidth, 1...65536)
        mobileInteger("training.actionWidth", $mobileTrainer.actionWidth, 1...65536)
        mobileInteger("training.summaryWidth", $mobileTrainer.summaryWidth, 1...65536)
        mobileInteger("training.futureDiversityPixels", $mobileTrainer.futureDiversityPixels, 1...65536)
        mobileInteger("training.simple.epochs", $mobileClassifier.simpleEpochs, 1...100000)
        mobileInteger("training.simple.batch", $mobileClassifier.simpleBatch, 1...4096)
        mobileInteger("training.mlp.epochs", $mobileClassifier.epochs, 1...100000)
        mobileInteger("training.mlp.batch", $mobileClassifier.batch, 1...4096)
        for (key, binding) in [
            ("training.learningRate", $mobileTrainer.learningRate),
            ("training.actionLossScale", $mobileTrainer.actionLossScale),
            ("training.mouseLossScale", $mobileTrainer.mouseLossScale),
            ("training.brightnessAugmentation", $mobileTrainer.brightnessAugmentation),
            ("training.contrastAugmentation", $mobileTrainer.contrastAugmentation),
            ("training.saturationAugmentation", $mobileTrainer.saturationAugmentation),
            ("training.sharpnessAugmentation", $mobileTrainer.sharpnessAugmentation),
            ("training.hueAugmentation", $mobileTrainer.hueAugmentation),
            ("training.currentFrameDropout", $mobileTrainer.currentFrameDropout),
            ("training.controlHistoryDropout", $mobileTrainer.controlHistoryDropout),
            ("training.futureDiversityWeight", $mobileTrainer.futureDiversityWeight),
            ("training.futureDiversityThreshold", $mobileTrainer.futureDiversityThreshold),
            ("training.simple.learningRate", $mobileClassifier.simpleLR),
            ("training.mlp.learningRate", $mobileClassifier.learningRate)
        ] { mobileNumber(key, binding, 0...100000) }
        mobileText("training.backbone", $mobileTrainer.backbone, ["mobilenet", "mobilenet_large", "resnet18", "resnet34", "resnet50", "resnet101", "efficientnet", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4"])
        mobileText("training.lossMode", $mobileTrainer.lossMode, ["mse", "weighted"])
        mobileText("training.initializationMode", $mobileTrainer.initializationMode, ["random", "imagenet", "core", "full"])
        mobileText("training.mouseMode", $mobileTrainer.mouseMode, ["auto", "cursor", "delta"])
        mobileText("training.simple.backbone", $mobileClassifier.simpleBackbone, ["mobilenet", "mobilenet_large", "resnet18", "resnet34", "resnet50"])
#endif
        return registry
    }

    private func configureRemote() {
        remote.stop()
        guard remoteEnabled, !remoteUsername.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        if UUID(uuidString: remoteDeviceID) == nil { remoteDeviceID = UUID().uuidString }
        remote.execute = { command, open in
            guard let project = projects.project(id: command.projectID) else {
                return .init(id: command.id, accepted: false, error: "Unsupported command or unknown project.")
            }
            if !open {
                guard projects.selectedProjectID == project.id else {
                    return .init(id: command.id, accepted: false, error: "Project is not active.")
                }
                switch command.action {
                case "experiments.refresh":
                    experimentSnapshot = ExperimentComparisonView.snapshot(output: project.checkpointPath)
                    experimentSnapshotDate = Date()
                    experimentSnapshotProject = project.id
                case "setting.set":
                    guard !busy, case .text(let field)? = command.arguments["field"],
                          let value = command.arguments["value"],
                          projectSettings().set(field, value: value) else {
                        return .init(id: command.id, accepted: false, error: "Setting unavailable, invalid, or host is busy.")
                    }
#if os(iOS)
                case "record.camera":
                    guard !busy, case .text(let cameraID)? = command.arguments["id"],
                          case .bool(let enabled)? = command.arguments["enabled"],
                          recorder.availableCameras.contains(where: { $0.id == cameraID }) else {
                        return .init(id: command.id, accepted: false, error: "Camera unavailable or host busy.")
                    }
                    var cameraIDs = recorder.configuration.mobileCameraIDs ?? []
                    if enabled && !cameraIDs.contains(cameraID) { cameraIDs.append(cameraID) }
                    if !enabled { cameraIDs.removeAll { $0 == cameraID } }
                    guard !enabled || recorder.canSelectCamera(cameraID),
                          MobileCameraRecorder.supportsCombination(cameraIDs) else {
                        return .init(id: command.id, accepted: false, error: "Unsupported camera combination.")
                    }
                    recorder.configuration.mobileCameraIDs = cameraIDs
                case "record.sensor":
                    guard !busy, case .text(let key)? = command.arguments["key"],
                          case .bool(let enabled)? = command.arguments["enabled"],
                          recorder.sensorAvailability[key] == true else {
                        return .init(id: command.id, accepted: false, error: "Sensor unavailable or host busy.")
                    }
                    var settings = recorder.configuration.mobileSensors ?? MobileSensorConfiguration()
                    switch key {
                    case "accelerometer": settings.accelerometer = enabled
                    case "gyroscope": settings.gyroscope = enabled
                    case "deviceMotion": settings.deviceMotion = enabled
                    case "location": settings.location = enabled
                    case "speed": settings.speed = enabled
                    case "compass": settings.compass = enabled
                    case "barometer": settings.barometer = enabled
                    default: return .init(id: command.id, accepted: false, error: "Unknown sensor.")
                    }
                    recorder.configuration.mobileSensors = settings
                case "training.mode":
                    guard !busy, case .text(let mode)? = command.arguments["value"],
                          ["vision", "simple", "mlp"].contains(mode) else {
                        return .init(id: command.id, accepted: false, error: "Invalid training approach or host busy.")
                    }
                    modelMode = mode
#endif
                case "record.start":
                    guard !busy else { return .init(id: command.id, accepted: false, error: "Host is busy.") }
                    let token = UUID()
                    remoteStartToken = token
                    remoteStartingAction = "record"
                    Task { @MainActor in
                        defer {
                            if remoteStartToken == token { remoteStartToken = nil; remoteStartingAction = nil }
                            publishRemoteState()
                        }
                        guard remoteStartToken == token, remoteStartingAction == "record", projects.selectedProjectID == project.id else { return }
                        await recorder.start(destination: URL(fileURLWithPath: project.destinationPath))
                    }
                case "record.stop":
                    guard recorder.isRecording || recorder.isWaiting || remoteStartingAction == "record" else {
                        return .init(id: command.id, accepted: false, error: "No active recording.")
                    }
                    if remoteStartingAction == "record", !recorder.isRecording, !recorder.isWaiting {
                        remoteStartToken = nil
                        remoteStartingAction = nil
                    }
                    else if recorder.isWaiting { recorder.cancelWaiting() }
                    else { Task { await recorder.stop() } }
#if os(macOS)
                case "benchmark.start", "benchmark.fineTune":
                    guard !busy, !trainer.dataset.isEmpty else { return .init(id: command.id, accepted: false, error: "Host is busy or dataset unavailable.") }
                    benchmark.start(dataset: trainer.dataset, output: trainer.output, python: trainer.python, confidence: mlp.confidence, monitor: trainer, fineTune: command.action == "benchmark.fineTune")
                case "benchmark.stop":
                    guard let process = benchmark.process else { return .init(id: command.id, accepted: false, error: "No active benchmark.") }
                    process.terminate()
                case "architecture.generate":
                    guard !busy else { return .init(id: command.id, accepted: false, error: "Host is busy.") }
                    architecture.generate(outputPath: trainer.output)
                case "record.equalize":
                    guard !busy else { return .init(id: command.id, accepted: false, error: "Host is busy.") }
                    do { try RecorderView.launchEqualization(dataset: project.destinationPath) }
                    catch { return .init(id: command.id, accepted: false, error: error.localizedDescription) }
                case "record.refreshTargets":
                    guard !busy else { return .init(id: command.id, accepted: false, error: "Host is busy.") }
                    Task { @MainActor in
                        await recorder.refreshTargets()
                        publishRemoteState()
                    }
                case "record.target":
                    guard !busy, case .text(let target)? = command.arguments["value"],
                          recorder.availableTargets.contains(where: { $0.id == target }) else {
                        return .init(id: command.id, accepted: false, error: "Capture source unavailable or host is busy.")
                    }
                    recorder.selectedTargetID = target
                case "play.start":
                    guard !busy else { return .init(id: command.id, accepted: false, error: "Host is busy.") }
                    let speedPath = UserDefaults.standard.string(forKey: "GameAINet.play.speedSession." + project.id) ?? ""
                    guard speedPath.isEmpty || FileManager.default.fileExists(atPath: URL(fileURLWithPath: speedPath).appendingPathComponent("speed_region.json").path) else {
                        return .init(id: command.id, accepted: false, error: "Invalid speedometer configuration.")
                    }
                    player.correctionDestination = URL(fileURLWithPath: project.destinationPath)
                    player.speedSession = speedPath.isEmpty ? nil : URL(fileURLWithPath: speedPath)
                    player.python = trainer.python
                    if player.checkpoint.isEmpty {
                        let folder = URL(fileURLWithPath: project.checkpointPath)
                        let candidate = folder.appendingPathComponent((modelMode == "vision" ? "advanced" : modelMode) + "/best.pt").path
                        let legacy = folder.appendingPathComponent("best.pt").path
                        player.checkpoint = modelMode == "vision" && !FileManager.default.fileExists(atPath: candidate) && FileManager.default.fileExists(atPath: legacy) ? legacy : candidate
                    }
                    player.singleFramePlayback = modelMode == "simple" || modelMode == "mlp"
                    player.captureConfiguration = recorder.configuration
                    player.selectedTargetID = recorder.selectedTargetID
                    let token = UUID()
                    remoteStartToken = token
                    remoteStartingAction = "play"
                    Task { @MainActor in
                        defer {
                            if remoteStartToken == token { remoteStartToken = nil; remoteStartingAction = nil }
                            publishRemoteState()
                        }
                        guard remoteStartToken == token, remoteStartingAction == "play", projects.selectedProjectID == project.id else { return }
                        await player.start(activateSelectedGame: true)
                    }
                case "play.testKey":
                    guard player.running, case .integer(let key)? = command.arguments["key"],
                          (0...255).contains(key), player.modelKeys.contains(key) else {
                        return .init(id: command.id, accepted: false, error: "Keyboard test unavailable.")
                    }
                    player.testKey(key)
                case "play.resume":
                    guard player.running, player.humanTakeover else { return .init(id: command.id, accepted: false, error: "No active human takeover.") }
                    player.resumeAfterTakeover()
                case "play.checkpoint":
                    guard !busy, case .text(let name)? = command.arguments["value"], ["best.pt", "latest.pt"].contains(name) else {
                        return .init(id: command.id, accepted: false, error: "Invalid checkpoint selection or host is busy.")
                    }
                    let root = URL(fileURLWithPath: project.checkpointPath)
                    let folder = modelMode == "vision" ? "advanced" : modelMode
                    let candidate = root.appendingPathComponent(folder).appendingPathComponent(name)
                    let legacy = root.appendingPathComponent(name)
                    let selected = modelMode == "vision" && !FileManager.default.fileExists(atPath: candidate.path) ? legacy : candidate
                    guard FileManager.default.fileExists(atPath: selected.path) else { return .init(id: command.id, accepted: false, error: "Checkpoint not found on host.") }
                    player.checkpoint = selected.path
                case "play.stop":
                    guard player.running || player.starting || remoteStartingAction == "play" else { return .init(id: command.id, accepted: false, error: "No active playback.") }
                    if remoteStartingAction == "play", !player.running, !player.starting {
                        remoteStartToken = nil
                        remoteStartingAction = nil
                    }
                    else { Task { await player.stop() } }
                case "training.mode":
                    guard !busy, case .text(let mode)? = command.arguments["value"],
                          ["vision", "simple", "mlp"].contains(mode) else {
                        return .init(id: command.id, accepted: false, error: "Invalid mode or host is busy.")
                    }
                    if modelMode != mode { player.checkpoint = "" }
                    modelMode = mode
                case "training.parameters":
                    guard !busy, case .text(let mode)? = command.arguments["mode"], mode == modelMode,
                          case .integer(let epochs)? = command.arguments["epochs"], (1...100000).contains(epochs),
                          case .integer(let batch)? = command.arguments["batch"], (1...4096).contains(batch),
                          case .number(let rate)? = command.arguments["learningRate"], rate.isFinite, rate > 0, rate <= 1 else {
                        return .init(id: command.id, accepted: false, error: "Invalid training parameters or host is busy.")
                    }
                    switch mode {
                    case "vision": trainer.epochs = epochs; trainer.batchSize = batch; trainer.learningRate = rate
                    case "simple": mlp.simpleEpochs = epochs; mlp.simpleBatch = batch; mlp.simpleLR = rate
                    case "mlp": mlp.epochs = epochs; mlp.batch = batch; mlp.learningRate = rate
                    default: return .init(id: command.id, accepted: false, error: "Unsupported training mode.")
                    }
                case "training.option":
                    guard !busy, case .text(let key)? = command.arguments["key"],
                          case .bool(let value)? = command.arguments["value"] else {
                        return .init(id: command.id, accepted: false, error: "Invalid option or host is busy.")
                    }
                    switch key {
                    case "training.resume" where modelMode == "vision": trainer.resumeTraining = value
                    case "training.simple.balance" where modelMode == "simple": mlp.simpleBalance = value
                    case "training.simple.includeNone" where modelMode == "simple": mlp.simpleIncludeNone = value
                    case "training.simple.simultaneous" where modelMode == "simple": mlp.simpleSimultaneous = value
                    default: return .init(id: command.id, accepted: false, error: "Option unavailable for selected training mode.")
                    }
                case "training.prepare":
                    guard !busy, modelMode != "vision", !trainer.dataset.isEmpty, !trainer.output.isEmpty else {
                        return .init(id: command.id, accepted: false, error: "Preprocessing unavailable or host is busy.")
                    }
                    let force = command.arguments["force"] == .bool(true)
                    mlp.start(command: "prepare", dataset: trainer.dataset, output: trainer.output,
                        python: trainer.python, simple: modelMode == "simple", monitor: trainer, forcePreprocess: force)
                case "training.start":
                    guard !busy, !trainer.dataset.isEmpty, !trainer.output.isEmpty else {
                        return .init(id: command.id, accepted: false, error: "Host is busy or training paths are missing.")
                    }
                    if modelMode == "vision" { trainer.start() }
                    else { mlp.start(command: "train", dataset: trainer.dataset, output: trainer.output, python: trainer.python, simple: modelMode == "simple", monitor: trainer) }
                case "training.stop":
                    guard trainer.running || mlp.running else { return .init(id: command.id, accepted: false, error: "No active training.") }
                    if trainer.running { trainer.stop() }
                    if mlp.running { mlp.stop() }
#endif
                case "record.option":
                    guard !busy, case .text(let key)? = command.arguments["key"],
                          case .bool(let value)? = command.arguments["value"] else {
                        return .init(id: command.id, accepted: false, error: "Invalid option or host is busy.")
                    }
                    switch key {
                    case "keyboard": recorder.configuration.captureKeyboard = value
                    case "mouseMovement": recorder.configuration.captureMouseMovement = value
                    case "mouseButtons": recorder.configuration.captureMouseButtons = value
                    case "scroll": recorder.configuration.captureScroll = value
                    case "audio": recorder.configuration.captureGameAudio = value
                    default: return .init(id: command.id, accepted: false, error: "Unknown recording option.")
                    }
                case "record.configuration":
                    guard !busy, case .text(let json)? = command.arguments["configuration"],
                          let config = try? JSONDecoder().decode(RecorderConfiguration.self, from: Data(json.utf8)),
                          RecorderConfiguration.frameRateOptions.contains(config.framesPerSecond),
                          (0.1...1).contains(config.centerFraction), (0...1).contains(config.jpegQuality),
                          (1...16).contains(config.parallelRecordingStreams ?? 1) else {
                        return .init(id: command.id, accepted: false, error: "Invalid configuration or host is busy.")
                    }
                    recorder.configuration = config
                default:
                    return .init(id: command.id, accepted: false, error: "Unsupported command.")
                }
                return .init(id: command.id, accepted: true, error: nil)
            }
            guard !busy || projects.selectedProjectID == project.id else {
                return .init(id: command.id, accepted: false, error: "Host is busy with another project.")
            }
            if projects.selectedProjectID != project.id { projects.open(project.root) }
            let accepted = projects.selectedProjectID == project.id
            publishRemoteCatalog()
            return .init(id: command.id, accepted: accepted, error: accepted ? nil : "Unable to open project.")
        }
        remote.snapshot = { projectID in remoteState(projectID) }
        remote.start(remoteCatalog())
    }

    private func remoteState(_ projectID: String) -> RemoteProtocol.Snapshot? {
        guard projectID == projects.selectedProjectID,
              let data = try? JSONEncoder().encode(recorder.configuration),
              let json = String(data: data, encoding: .utf8) else { return nil }
        var fields: [String: RemoteProtocol.Value] = [
            "record.destination": .text(projects.project(id: projectID)?.destinationPath ?? ""),
            "record.configuration": .text(json),
            "record.recording": .bool(recorder.isRecording),
            "record.waiting": .bool(recorder.isWaiting || remoteStartingAction == "record"),
            "record.status": .text(recorder.status),
            "record.error": recorder.errorText.map { .text($0) } ?? .null,
            "record.frames": .integer(recorder.statistics.frames),
            "record.bytes": .text(String(recorder.statistics.bytes)),
            "record.keys": .integer(recorder.statistics.keys),
            "record.moves": .integer(recorder.statistics.moves),
            "record.clicks": .integer(recorder.statistics.clicks),
            "record.scrolls": .integer(recorder.statistics.scrolls),
            "record.sensorSamples": .integer(recorder.statistics.sensorSamples),
            "record.elapsed": .number(recorder.statistics.elapsed),
            "record.fpsHistory": .array(recorder.statistics.fpsHistory.map { .integer($0) }),
            "record.eventRateHistory": .array(recorder.statistics.eventRateHistory.map { .integer($0) }),
            "record.frameHistory": .array(recorder.statistics.frameHistory.map { .integer($0) }),
            "record.inputHistory": .array(recorder.statistics.inputHistory.map { .integer($0) }),
            "host.busy": .bool(busy)
        ]
#if os(iOS)
        let mobileSensors = recorder.configuration.mobileSensors ?? MobileSensorConfiguration()
        let cameraIDs = recorder.configuration.mobileCameraIDs ?? []
        fields["record.cameras"] = .array(recorder.availableCameras.map { camera in
            .object(["id": .text(camera.id), "name": .text(camera.name),
                     "selected": .bool(cameraIDs.contains(camera.id)),
                     "canSelect": .bool(recorder.canSelectCamera(camera.id))])
        })
        fields["record.sensors"] = .object([
            "accelerometer": .bool(mobileSensors.accelerometer),
            "gyroscope": .bool(mobileSensors.gyroscope),
            "deviceMotion": .bool(mobileSensors.deviceMotion),
            "location": .bool(mobileSensors.location),
            "speed": .bool(mobileSensors.speed),
            "compass": .bool(mobileSensors.compass),
            "barometer": .bool(mobileSensors.barometer)
        ])
        fields["record.sensorAvailability"] = .object(recorder.sensorAvailability.mapValues { .bool($0) })
        fields["record.hasCaptureSource"] = .bool(!cameraIDs.isEmpty)
        fields["record.sourceDimensions"] = .text(recorder.selectedSourceDimensions)
        fields["training.mode"] = .text(modelMode)
        fields["training.epochs"] = .integer(mobileTrainer.epochs)
        fields["training.batchSize"] = .integer(mobileTrainer.batchSize)
        fields["training.learningRate"] = .number(mobileTrainer.learningRate)
        fields["training.simple.epochs"] = .integer(mobileClassifier.simpleEpochs)
        fields["training.simple.batch"] = .integer(mobileClassifier.simpleBatch)
        fields["training.simple.learningRate"] = .number(mobileClassifier.simpleLR)
        fields["training.mlp.epochs"] = .integer(mobileClassifier.epochs)
        fields["training.mlp.batch"] = .integer(mobileClassifier.batch)
        fields["training.mlp.learningRate"] = .number(mobileClassifier.learningRate)
        fields["training.running"] = .bool(false)
        fields["training.status"] = .text("Training execution unavailable on this device")
        fields["training.dataset"] = .text(projects.project(id: projectID)?.destinationPath ?? "")
        fields["training.output"] = .text(projects.project(id: projectID)?.checkpointPath ?? "")
        fields["training.classifier.running"] = .bool(false)
#endif
#if os(macOS)
        fields["record.target"] = .text(recorder.selectedTargetID)
        fields["record.sourceDimensions"] = .text(recorder.selectedSourceDimensions)
        fields["record.targets"] = .array(recorder.availableTargets.map { .object(["id": .text($0.id), "name": .text($0.name)]) })
        fields["training.mode"] = .text(modelMode)
        fields["training.dataset"] = .text(trainer.dataset)
        fields["training.output"] = .text(trainer.output)
        fields["training.advanced.logs"] = .array(trainer.logLines.suffix(160).map { .text($0) })
        fields["training.classifier.logs"] = .array(mlp.lines.suffix(160).map { .text($0) })
        fields["training.classifier.overallProgress"] = .number(mlp.progress)
        fields["training.classifier.preprocessETA"] = mlp.preprocessETA.flatMap { $0.isFinite ? .number($0) : nil } ?? .null
        fields["training.running"] = .bool(trainer.running)
        fields["training.status"] = .text(trainer.status)
        fields["training.currentEpoch"] = .integer(trainer.currentEpoch)
        fields["training.targetEpoch"] = .integer(trainer.targetEpoch)
        fields["training.phase"] = .text(trainer.phase)
        fields["training.phaseProgress"] = .number(trainer.phaseProgress)
        fields["training.overallProgress"] = .number(trainer.overallProgress)
        fields["training.epochETA"] = trainer.epochETA.map { .number($0) } ?? .null
        fields["training.totalETA"] = trainer.totalETA.map { .number($0) } ?? .null
        fields["training.epochs"] = .integer(trainer.epochs)
        fields["training.batchSize"] = .integer(trainer.batchSize)
        fields["training.learningRate"] = .number(trainer.learningRate)
        fields["training.backbone"] = .text(trainer.backbone)
        fields["training.resume"] = .bool(trainer.resumeTraining)
        fields["training.keyboardVocabulary"] = .array((remoteKeyboardDataset == trainer.dataset ? remoteKeyboardKeys : [:]).sorted { $0.key < $1.key }.map { key, count in
            .object(["code": .integer(key), "name": .text(InputFrequencyReader.keyName(key)), "count": .integer(count)])
        })
        fields["training.distributionKeys"] = .array(trainer.distributionKeys.map { .integer($0) })
        fields["training.distributions"] = .object(trainer.distributions.mapValues { values in .array(values.map { .number($0) }) })
        fields["training.inferenceMedianMs"] = trainer.inferenceMedianMs.map { .number($0) } ?? .null
        fields["training.inferenceP95Ms"] = trainer.inferenceP95Ms.map { .number($0) } ?? .null
        func metric(_ value: Double?) -> RemoteProtocol.Value {
            guard let value, value.isFinite else { return .null }
            return .number(value)
        }
        fields["training.advanced.history"] = .array(trainer.points.map { point in
            .object(["epoch": .integer(point.epoch), "train": metric(point.train),
                     "validation": metric(point.validation), "keyboard": metric(point.keyboard),
                     "mouse": metric(point.mouse), "trainKeyboard": metric(point.trainKeyboard),
                     "trainMouse": metric(point.trainMouse), "trainMSE": metric(point.trainMSE),
                     "validationMSE": metric(point.validationMSE)])
        })
        fields["training.classifier.running"] = .bool(mlp.running)
        fields["training.classifier.status"] = .text(mlp.status)
        fields["training.classifier.currentEpoch"] = .integer(mlp.currentEpoch)
        fields["training.classifier.targetEpoch"] = .integer(mlp.targetEpoch)
        fields["training.classifier.phase"] = .text(mlp.phase)
        fields["training.classifier.phaseProgress"] = metric(mlp.phaseProgress)
        fields["training.classifier.epochETA"] = metric(mlp.epochETA)
        fields["training.classifier.totalETA"] = metric(mlp.totalETA)
        fields["training.classifier.trainLoss"] = metric(mlp.trainLoss)
        fields["training.classifier.validationLoss"] = metric(mlp.validationLoss)
        fields["training.classifier.validationAccuracy"] = metric(mlp.validationAccuracy)
        fields["training.classifier.history"] = .array(mlp.points.map { point in
            .object(["epoch": .integer(point.epoch), "train": metric(point.train),
                     "validation": metric(point.validation), "accuracy": metric(point.accuracy)])
        })
        fields["training.classifier.distributionKeys"] = .array(mlp.distributionKeys.map { .integer($0) })
        fields["training.classifier.distributions"] = .object(mlp.distributions.mapValues { $0.map { metric($0) } }.mapValues { .array($0) })
        fields["training.simple.epochs"] = .integer(mlp.simpleEpochs)
        fields["training.simple.batch"] = .integer(mlp.simpleBatch)
        fields["training.simple.learningRate"] = metric(mlp.simpleLR)
        fields["training.simple.backbone"] = .text(mlp.simpleBackbone)
        fields["training.simple.balance"] = .bool(mlp.simpleBalance)
        fields["training.simple.includeNone"] = .bool(mlp.simpleIncludeNone)
        fields["training.simple.simultaneous"] = .bool(mlp.simpleSimultaneous)
        fields["training.mlp.epochs"] = .integer(mlp.epochs)
        fields["training.mlp.batch"] = .integer(mlp.batch)
        fields["training.mlp.learningRate"] = metric(mlp.learningRate)
        fields["training.mlp.detector"] = .text(mlp.detector)
        fields["play.running"] = .bool(player.running)
        fields["play.starting"] = .bool(player.starting || remoteStartingAction == "play")
        fields["play.stopping"] = .bool(player.stopping)
        fields["play.status"] = .text(player.status)
        fields["play.predictions"] = .integer(player.predictions)
        fields["play.capturedFrames"] = .integer(player.capturedFrames)
        fields["play.fps"] = metric(player.actualInferenceFPS)
        fields["play.latency.latest"] = metric(player.latestLatencyMs)
        fields["play.latency.mean"] = metric(player.meanLatencyMs)
        fields["play.latency.max"] = metric(player.maxLatencyMs)
        fields["play.latency.p95"] = metric(player.p95LatencyMs)
        fields["play.activeKeys"] = .array(player.activeKeys.map { .integer($0) })
        fields["play.executedActions"] = .integer(player.executedActions)
        fields["play.inferenceState"] = .text(player.inferenceState)
        fields["play.humanTakeover"] = .bool(player.humanTakeover)
        let remoteSpeedPath = UserDefaults.standard.string(forKey: "GameAINet.play.speedSession." + projectID) ?? ""
        fields["play.speedSessionName"] = .text(remoteSpeedPath.isEmpty ? "No speedometer configured" : URL(fileURLWithPath: remoteSpeedPath).lastPathComponent)
        fields["play.speedConfigured"] = .bool(!remoteSpeedPath.isEmpty && FileManager.default.fileExists(atPath: URL(fileURLWithPath: remoteSpeedPath).appendingPathComponent("speed_region.json").path))
        fields["play.checkpointName"] = .text(URL(fileURLWithPath: player.checkpoint).lastPathComponent)
        fields["play.checkpointSelected"] = .bool(!player.checkpoint.isEmpty)
        fields["play.captureKeyboard"] = .bool(player.captureConfiguration.captureKeyboard)
        fields["play.captureMouseButtons"] = .bool(player.captureConfiguration.captureMouseButtons)
        fields["play.captureMouseMovement"] = .bool(player.captureConfiguration.captureMouseMovement)
        let resumeFolder = modelMode == "vision" ? "advanced" : modelMode
        fields["training.resumeAvailable"] = .bool(projects.project(id: projectID).map {
            FileManager.default.fileExists(atPath: URL(fileURLWithPath: $0.checkpointPath).appendingPathComponent(resumeFolder).appendingPathComponent("latest.pt").path)
        } ?? false)
        fields["play.checkpointOptions"] = .array(["best.pt", "latest.pt"].filter { name in
            guard let project = projects.project(id: projectID) else { return false }
            let root = URL(fileURLWithPath: project.checkpointPath)
            return FileManager.default.fileExists(atPath: root.appendingPathComponent(modelMode == "vision" ? "advanced" : modelMode).appendingPathComponent(name).path)
                || (modelMode == "vision" && FileManager.default.fileExists(atPath: root.appendingPathComponent(name).path))
        }.map { .text($0) })
        for (name, stats) in benchmark.stats {
            fields["benchmark.stats." + name] = .object(stats.filter { $0.value.isFinite }.mapValues { .number($0) })
        }
        for (name, error) in benchmark.errors { fields["benchmark.errors." + name] = .text(error) }
        fields["benchmark.running"] = .bool(benchmark.process != nil)
        fields["benchmark.fineTuning"] = .bool(benchmark.fineTuning)
        fields["benchmark.status"] = .text(benchmark.status)
        fields["benchmark.latest"] = .integer(benchmark.latest)
        fields["benchmark.total"] = .integer(benchmark.total)
        fields["benchmark.trainingEpoch"] = .integer(benchmark.trainingEpoch)
        fields["benchmark.trainingTotal"] = .integer(benchmark.trainingTotal)
        fields["benchmark.annotationCount"] = .integer(benchmark.annotationCount)
        fields["benchmark.trainingElapsed"] = metric(benchmark.trainingElapsed)
        fields["benchmark.trainingETA"] = metric(benchmark.trainingETA)
        fields["benchmark.trainingMetrics"] = .object(benchmark.trainingMetrics.mapValues { metric($0) })
        fields["benchmark.stats"] = .object(benchmark.stats.mapValues { .object($0.mapValues { metric($0) }) })
        fields["benchmark.errors"] = .object(benchmark.errors.mapValues { .text($0) })
        fields["benchmark.resolutions"] = .object(benchmark.resolutions.mapValues { .text($0) })
        fields["benchmark.teacherStatus"] = .text(benchmark.teacherStatus)
        fields["benchmark.consoleLog"] = .text(benchmark.consoleLog)
        fields["architecture.running"] = .bool(architecture.isGenerating)
        fields["architecture.status"] = .text(architecture.status)
        fields["architecture.error"] = architecture.generationError.map { .text($0) } ?? .null
        fields["architecture.available"] = .bool(architecture.documentURL != nil)
        fields["host.maximumCacheGiB"] = metric(TrainingController.maximumCacheGiB)
        fields["play.suppressedActions"] = .integer(player.suppressedActions)
        fields["play.cancelledActions"] = .integer(player.cancelledActions)
        fields["play.duplicateActions"] = .integer(player.duplicateActions)
        fields["play.recoveryActions"] = .integer(player.recoveryActions)
        fields["play.deferredKeyTransitions"] = .integer(player.deferredKeyTransitions)
        fields["play.speedKmh"] = metric(player.speedKmh)
        fields["play.predictedSpeedKmh"] = metric(player.predictedSpeedKmh)
        fields["play.dynamicThreshold"] = metric(player.dynamicThreshold)
        fields["play.predictionThreshold"] = metric(player.predictionThreshold)
        fields["play.noKeyProbability"] = metric(player.noKeyProbability)
        fields["play.focusState"] = .text(player.focusState)
        fields["play.lastExecuted"] = .text(player.lastExecuted)
        fields["play.predictionAge"] = .text(player.predictionAge)
        fields["play.stuckStatus"] = .text(player.stuckStatus)
        fields["play.speedStatus"] = .text(player.speedStatus)
        fields["play.mousePredictionStatus"] = .text(player.mousePredictionStatus)
        fields["play.modelKeys"] = .array(player.modelKeys.map { .integer($0) })
        fields["play.desiredKeys"] = .array(player.desiredKeys.map { .integer($0) })
        fields["play.activeButtons"] = .array(player.activeButtons.map { .integer($0) })
        fields["play.keyProbabilities"] = .object(player.keyProbabilities.mapValues { metric($0) })
        fields["play.keyThresholds"] = .object(player.keyThresholds.mapValues { metric($0) })
        fields["training.classifier.preprocessCompleted"] = .integer(mlp.preprocessCompleted)
        fields["training.classifier.preprocessTotal"] = .integer(mlp.preprocessTotal)
        fields["training.classifier.preprocessFPS"] = metric(mlp.preprocessFPS)
        fields["training.classifier.preprocessElapsed"] = metric(mlp.preprocessElapsed)
#endif
        if experimentSnapshotProject != projectID || Date().timeIntervalSince(experimentSnapshotDate) >= 5 {
            experimentSnapshot = ExperimentComparisonView.snapshot(output: projects.project(id: projectID)?.checkpointPath ?? "")
            experimentSnapshotProject = projectID
            experimentSnapshotDate = Date()
        }
        fields["experiments.histories"] = experimentSnapshot
        fields.merge(projectSettings().fields) { _, registered in registered }
        return .init(projectID: projectID, revision: remoteRevision, fields: fields)
    }

    private func publishRemoteState() {
        guard remoteEnabled, !remote.devices.isEmpty else { return }
        let now = Date()
        guard now.timeIntervalSince(lastRemotePublication) >= 0.2 else { return }
        lastRemotePublication = now
        remoteRevision &+= 1
        if let state = remoteState(projects.selectedProjectID) { remote.publish(state) }
    }

    private func publishRemoteCatalog() {
        guard remoteEnabled else { return }
        remote.updateCatalog(remoteCatalog())
    }

    private func selectTab(_ value: Int) {
#if os(iOS)
        if remoteSelection == nil && [2, 3, 4].contains(value) { unavailableFeature = "This feature is not yet available on iPhone or iPad."; return }
#endif
        selectedTab = value
    }
    private func newProject() {
#if os(macOS)
        projects.promptNew()
#else
        projectName = ""; showProjects = true
#endif
    }
    private func openProject() {
#if os(macOS)
        projects.openPanel()
#else
        showProjects = true
#endif
    }
#if os(macOS)
    private func installSearchMonitor() {
        guard searchMonitor == nil else { return }
        searchMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            guard searchEnabled, event.window?.isKeyWindow == true, event.window?.attachedSheet == nil else { return event }
            if event.keyCode == 53 && searchFocused {
                searchQuery = ""; searchFocused = false; return nil
            }
            guard event.keyCode == 49, !event.isARepeat, !searchFocused,
                  event.modifierFlags.intersection([.command, .option, .control, .shift]).isEmpty,
                  !(event.window?.firstResponder is NSTextView) else { return event }
            searchFocused = true
            return nil
        }
    }

    nonisolated private static func randomRecentScreenshot(in root: String?) -> URL? {
        guard let root else { return nil }
        let fm = FileManager.default
        let base = URL(fileURLWithPath: root)
        func directories(_ url: URL) -> [URL] {
            ((try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])) ?? []).filter {
                (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
            }
        }
        let sessions = directories(base).filter { $0.lastPathComponent.hasPrefix("session_") }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
        for session in sessions.isEmpty ? [base] : sessions {
            let folders = [session.appendingPathComponent("frames")] + directories(session).filter {
                $0.lastPathComponent.hasPrefix("stream_")
            }.map { $0.appendingPathComponent("frames") }
            for folder in folders.shuffled() {
                let images = (try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
                if let image = images.filter({ ["jpg", "jpeg", "png", "heic", "webp"].contains($0.pathExtension.lowercased()) }).randomElement() {
                    return image
                }
            }
        }
        return nil
    }

#endif
    private var busy: Bool {
        if remoteStartingAction != nil { return true }
#if os(macOS)
        return recorder.isRecording || recorder.isWaiting || trainer.running || mlp.running || player.running || player.starting || player.stopping || benchmark.process != nil || architecture.isGenerating
#else
        return recorder.isRecording || recorder.isWaiting
#endif
    }
#if os(macOS)
    private func refreshRemoteKeyboard() {
        guard remoteEnabled, !remote.devices.isEmpty else { return }
        let dataset = trainer.dataset
        if remoteKeyboardDataset != dataset {
            remoteKeyboardTask?.cancel()
            remoteKeyboardTask = nil
            remoteKeyboardDataset = dataset
            remoteKeyboardKeys = [:]
            remoteKeyboardRefresh = .distantPast
        }
        guard !dataset.isEmpty, remoteKeyboardTask == nil,
              Date().timeIntervalSince(remoteKeyboardRefresh) >= 10 else { return }
        remoteKeyboardRefresh = Date()
        remoteKeyboardTask = Task { @MainActor in
            let keys = await Task.detached(priority: .utility) {
                InputFrequencyReader.keyboardPressCounts(URL(fileURLWithPath: dataset))
            }.value
            guard !Task.isCancelled, remoteKeyboardDataset == dataset else { return }
            remoteKeyboardKeys = keys
            remoteKeyboardTask = nil
            publishRemoteState()
        }
    }
#endif

#if os(macOS)
    private func saveKeyboardSelection(_ keys: Set<Int>?, dataset: String, mode: String, associatedDataset: String?) {
        guard associatedDataset == dataset else { return }
        let storageKey = "GameAINet.keyboardSelections." + mode
        var saved = UserDefaults.standard.dictionary(forKey: storageKey) ?? [:]
        saved[dataset] = keys.map { $0.sorted() }
        UserDefaults.standard.set(saved, forKey: storageKey)
    }

    private func storedKeyboardSelection(dataset: String, mode: String) -> Set<Int>? {
        (UserDefaults.standard.dictionary(forKey: "GameAINet.keyboardSelections." + mode)?[dataset] as? [Int]).map { Set($0) }
    }
#endif

    private func applyProject() {
#if os(macOS)
        benchmark.resetResults()
        architecture.resetResults()
#endif
        guard let p = projects.project(id: projects.selectedProjectID) else {
#if os(macOS)
            if !trainer.dataset.isEmpty {
                saveKeyboardSelection(trainer.selectedAdvancedKeys, dataset: trainer.dataset, mode: "advanced", associatedDataset: trainer.advancedSelectionDataset)
                saveKeyboardSelection(mlp.selectedSimpleKeys, dataset: trainer.dataset, mode: "simple", associatedDataset: mlp.simpleSelectionDataset)
            }
            trainer.dataset = ""
            trainer.output = ""
#endif
            return
        }
        recorder.configuration = p.configuration
#if os(macOS)
        recorder.capturePreferenceProject = p.id
        let previousDataset = trainer.dataset
        if !previousDataset.isEmpty {
            saveKeyboardSelection(trainer.selectedAdvancedKeys, dataset: previousDataset, mode: "advanced", associatedDataset: trainer.advancedSelectionDataset)
            saveKeyboardSelection(mlp.selectedSimpleKeys, dataset: previousDataset, mode: "simple", associatedDataset: mlp.simpleSelectionDataset)
        }
        trainer.dataset = p.destinationPath
        if trainer.advancedSelectionDataset != trainer.dataset {
            trainer.selectedAdvancedKeys = storedKeyboardSelection(dataset: trainer.dataset, mode: "advanced")
            trainer.advancedSelectionDataset = trainer.dataset
        }
        if mlp.simpleSelectionDataset != trainer.dataset {
            mlp.selectedSimpleKeys = storedKeyboardSelection(dataset: trainer.dataset, mode: "simple")
            mlp.simpleSelectionDataset = trainer.dataset
        }
        trainer.output = p.checkpointPath
        if !trainer.running { trainer.restoreMetrics() }
        if !mlp.running { mlp.restoreMetrics(output: p.checkpointPath, simple: modelMode == "simple") }
        refreshRemoteKeyboard()
#endif
        Task { await recorder.refreshTargets() }
    }

#if os(macOS)
    private func openManagement() {
        let window = NSWindow(contentViewController: NSHostingController(rootView: ProjectManagementView(store: projects)))
        window.title = "Project Management"
        window.isReleasedWhenClosed = false
        window.makeKeyAndOrderFront(nil)
    }
#endif
}

#if os(macOS)
private struct WindowCloseObserver: NSViewRepresentable {
    let onClose: () -> Void
    func makeNSView(context: Context) -> NSView {
        let view = WindowObserverView()
        view.onClose = onClose
        return view
    }
    func updateNSView(_ nsView: NSView, context: Context) {
        (nsView as? WindowObserverView)?.onClose = onClose
    }
}

private final class WindowObserverView: NSView {
    var onClose: (() -> Void)?
    private weak var observedWindow: NSWindow?
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if let observedWindow {
            NotificationCenter.default.removeObserver(self, name: NSWindow.willCloseNotification, object: observedWindow)
        }
        observedWindow = window
        if let window {
            window.titlebarAppearsTransparent = true
            window.styleMask.insert(.fullSizeContentView)
            NotificationCenter.default.addObserver(self, selector: #selector(windowWillClose(_:)), name: NSWindow.willCloseNotification, object: window)
        }
    }
    @objc private func windowWillClose(_ notification: Notification) {
        onClose?()
    }
    deinit {
        NotificationCenter.default.removeObserver(self)
    }
}

#endif
private struct ExperimentComparisonView: View {
    let output: String
    var session: ProjectSessionBindings = .local
    @State private var histories: [History] = []
    @State private var selectedEpoch: Int?
    @State private var validation = true
    private struct Sample: Identifiable {
        let epoch: Int
        let train: Double?
        let validation: Double?
        let accuracy: Double?
        var id: Int { epoch }
    }
    private struct History: Identifiable {
        let id: String
        let title: String
        let samples: [Sample]
    }
    private static func loadHistories(output: String) -> [History] {
        guard !output.isEmpty else { return [] }
        return [("advanced", "Advanced Vision"), ("simple", "Simple Vision"), ("mlp", "YOLO + MLP")].map { folder, title in
            let url = URL(fileURLWithPath: output).appendingPathComponent(folder).appendingPathComponent("metrics.csv")
            guard let csv = try? String(contentsOf: url, encoding: .utf8) else { return History(id: folder, title: title, samples: []) }
            let rows = csv.split(whereSeparator: \.isNewline)
            guard let first = rows.first else { return History(id: folder, title: title, samples: []) }
            let headers = first.split(separator: ",", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
            var samples: [Int: Sample] = [:]
            for row in rows.dropFirst() {
                let fields = row.split(separator: ",", omittingEmptySubsequences: false)
                func value(_ names: [String]) -> Double? {
                    guard let index = headers.firstIndex(where: { names.contains($0) }), fields.indices.contains(index),
                          let v = Double(fields[index].trimmingCharacters(in: .whitespacesAndNewlines)), v.isFinite else { return nil }
                    return v
                }
                guard let e = value(["epoch"]), let epoch = Int(exactly: e) else { continue }
                samples[epoch] = Sample(epoch: epoch, train: value(["train_loss", "train"]), validation: value(["val_loss", "validation_loss", "val"]), accuracy: folder == "advanced" ? nil : value(["accuracy", "val_accuracy", "validation_accuracy", "key_accuracy", "val_key_accuracy"]))
            }
            return History(id: folder, title: title, samples: samples.values.sorted { $0.epoch < $1.epoch })
        }
    }
    private func reload() {
        guard !session.isRemote else { return }
        histories = Self.loadHistories(output: output)
    }
    private var displayedHistories: [History] {
        guard session.isRemote else { return histories }
        guard case .array(let entries)? = session.value("experiments.histories") else { return [] }
        return entries.compactMap { entry in
            guard case .object(let fields) = entry, case .text(let id)? = fields["id"],
                  case .text(let title)? = fields["title"], case .array(let rows)? = fields["samples"] else { return nil }
            let samples: [Sample] = rows.compactMap { row in
                guard case .object(let values) = row, case .integer(let epoch)? = values["epoch"] else { return nil }
                func number(_ key: String) -> Double? {
                    guard case .number(let v)? = values[key], v.isFinite else { return nil }; return v
                }
                return Sample(epoch: epoch, train: number("train"), validation: number("validation"), accuracy: number("accuracy"))
            }
            return History(id: id, title: title, samples: samples)
        }
    }
    static func snapshot(output: String) -> RemoteProtocol.Value {
        .array(loadHistories(output: output).map { history in
            .object(["id": .text(history.id), "title": .text(history.title), "samples": .array(history.samples.map { sample in
                .object(["epoch": .integer(sample.epoch), "train": sample.train.map { .number($0) } ?? .null,
                         "validation": sample.validation.map { .number($0) } ?? .null, "accuracy": sample.accuracy.map { .number($0) } ?? .null])
            })])
        })
    }
    private func number(_ v: Double?) -> String { v.map { String(format: "%.6g", $0) } ?? "—" }
    var body: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                WorkspaceHeading(title: "Experiments", subtitle: "Compare training results", icon: "chart.xyaxis.line", trailing: AnyView(Button("Refresh", systemImage: "arrow.clockwise") { session.action("experiments.refresh") { reload() } }.buttonStyle(.glass)))
            GlassEffectContainer(spacing: 12) {
            WorkspaceMosaic(viewport: viewport.size) {
                Group {
                    ForEach(displayedHistories) { h in
                        WorkspacePanel(title: h.title, icon: "chart.bar", compact: true) {
                            if h.samples.isEmpty { Text("No saved history").foregroundStyle(.secondary) }
                            else {
                                LabeledContent("Completed epoch", value: String(h.samples.last?.epoch ?? 0))
                                LabeledContent("Final train loss", value: number(h.samples.last?.train))
                                LabeledContent("Final validation loss", value: number(h.samples.last?.validation))
                                LabeledContent("Best validation loss", value: number(h.samples.compactMap(\.validation).min()))
                                LabeledContent("Best loss epoch", value: h.samples.filter { $0.validation != nil }.min { ($0.validation ?? .infinity) < ($1.validation ?? .infinity) }.map { String($0.epoch) } ?? "—")
                                LabeledContent("Final key accuracy", value: h.samples.last?.accuracy.map { String(format: "%.2f%%", $0 * 100) } ?? "—")
                                LabeledContent("Best key accuracy", value: h.samples.compactMap(\.accuracy).max().map { String(format: "%.2f%%", $0 * 100) } ?? "—")
                            }
                        }.workspaceCell(.medium)
                    }
                }
                    ForEach(displayedHistories) { h in
                        VStack(alignment: .leading, spacing: 12) {
                            HStack { Text("Loss display · \(h.title)").font(.headline); EducationInfoButton(topic: "loss"); Spacer(); Picker("Loss", selection: $validation) { Text("Training").tag(false); Text("Validation").tag(true) }.pickerStyle(.segmented).labelsHidden().fixedSize() }
                            if h.samples.isEmpty {
                                ContentUnavailableView("No saved history", systemImage: "chart.xyaxis.line")
                            } else {
                                Chart {
                                    ForEach(h.samples) { p in
                                        if let v = validation ? p.validation : p.train {
                                            LineMark(x: .value("Epoch", p.epoch), y: .value("Loss", v))
                                                .foregroundStyle(h.id == "advanced" ? Color.blue : h.id == "simple" ? Color.purple : Color.teal)
                                            PointMark(x: .value("Epoch", p.epoch), y: .value("Loss", v))
                                                .foregroundStyle(h.id == "advanced" ? Color.blue : h.id == "simple" ? Color.purple : Color.teal)
                                                .symbolSize(16)
                                        }
                                    }
                                    if let selectedEpoch { RuleMark(x: .value("Epoch", selectedEpoch)).foregroundStyle(.secondary) }
                                }
                                .chartXAxisLabel("Epoch").chartYAxisLabel("Original loss")
                                .chartXSelection(value: $selectedEpoch)
                                .frame(maxHeight: .infinity)
                                if let selectedEpoch {
                                    LabeledContent("Epoch \(selectedEpoch)", value: number(h.samples.first { $0.epoch == selectedEpoch }.flatMap { validation ? $0.validation : $0.train }))
                                }
                            }
                        }.padding(16).frame(maxWidth: .infinity, minHeight: 300, alignment: .topLeading)
                            .glassEffect(in: .rect(cornerRadius: 24)).workspaceCell(.large)
                    }
                    ForEach(displayedHistories) { h in
                        VStack(alignment: .leading, spacing: 10) {
                            HStack { Text("Generalization gap · \(h.title)").font(.headline); EducationInfoButton(topic: "gap") }
                            let paired = h.samples.filter { $0.train != nil && $0.validation != nil }
                            if paired.isEmpty {
                                ContentUnavailableView("No paired measurements", systemImage: "chart.xyaxis.line")
                            } else {
                                Chart {
                                    RuleMark(y: .value("Zero", 0)).foregroundStyle(.secondary)
                                    ForEach(paired) { p in
                                        if let train = p.train, let val = p.validation {
                                            LineMark(x: .value("Epoch", p.epoch), y: .value("Gap", val - train))
                                                .foregroundStyle(h.id == "advanced" ? Color.blue : h.id == "simple" ? Color.purple : Color.teal)
                                            PointMark(x: .value("Epoch", p.epoch), y: .value("Gap", val - train))
                                                .foregroundStyle(h.id == "advanced" ? Color.blue : h.id == "simple" ? Color.purple : Color.teal).symbolSize(12)
                                        }
                                    }
                                }.chartXAxisLabel("Epoch").chartYAxisLabel("Validation − training loss").frame(maxHeight: .infinity)
                                if let last = paired.last, let train = last.train, let val = last.validation {
                                    LabeledContent("Latest gap · epoch \(last.epoch)", value: number(val - train))
                                }
                            }
                        }.padding(16).frame(maxWidth: .infinity, minHeight: 280, alignment: .topLeading)
                            .glassEffect(in: .rect(cornerRadius: 24)).workspaceCell(.large)
                    }
                WorkspacePanel(title: "Standardized evaluation", icon: "slider.horizontal.3", infoTopic: "standardized-evaluation") {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 180))], spacing: 10) {
                        ForEach(["Macro F1", "Micro F1", "Exact match accuracy", "Balanced accuracy", "Macro precision", "Macro recall", "Action frequency MAE"], id: \.self) { metric in
                            VStack(alignment: .leading, spacing: 6) {
                                Text(metric).font(.subheadline.weight(.medium))
                                Text("—").font(.title.monospacedDigit())
                                
                            }.padding(4).frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }.workspaceCell(.medium)
                WorkspacePanel(title: "Recorded validation key accuracy", icon: "chart.xyaxis.line", kind: .chart, infoTopic: "accuracy") {
                Text("Historical classifier measurements only · not a standardized evaluation").font(.caption).foregroundStyle(.secondary)
                Chart {
                    ForEach(displayedHistories) { h in
                        ForEach(h.samples) { p in
                            if let v = p.accuracy {
                                LineMark(x: .value("Epoch", p.epoch), y: .value("Accuracy (%)", v * 100)).foregroundStyle(by: .value("Method", h.title))
                                PointMark(x: .value("Epoch", p.epoch), y: .value("Accuracy (%)", v * 100)).foregroundStyle(by: .value("Method", h.title)).symbolSize(12)
                            }
                        }
                    }
                }.chartYScale(domain: 0...100).chartXAxisLabel("Epoch").chartYAxisLabel("Accuracy (%)").frame(maxHeight: .infinity)
                Text("Advanced Vision does not currently record this classifier metric. A shared evaluation dataset and evaluator are required for a fair three-way comparison.").font(.caption).foregroundStyle(.secondary)
                }.workspaceCell(.large)
            }
            }
            }
        }.task(id: output) { reload() }
    }
}


