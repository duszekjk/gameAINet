import SwiftUI
import Charts
import AppKit

@main
struct GameAINetApp: App {
    @StateObject private var recorder = Recorder()
    @StateObject private var trainer = TrainingController()
    @StateObject private var mlp = MLPTrainingController()
    @StateObject private var player = PlayController()
    @StateObject private var projects = ProjectStore()
    @State private var selectedTab = 0
    @State private var searchQuery = ""
    @State private var searchMonitor: Any?
    @FocusState private var searchFocused: Bool
    private var searchEnabled: Bool { !recorder.isRecording && !recorder.isWaiting && !player.running && !player.starting && !player.stopping }
    @State private var workspaceScreenshot: NSImage?
    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
    @AppStorage("GameAINet.simple.simultaneous") private var simultaneous = true
    @AppStorage("GameAINet.simple.includeNone") private var includeNone = true

    init() {
        // A SwiftPM executable launched from Terminal may otherwise remain non-activating.
        NSApplication.shared.setActivationPolicy(.regular)
    }

    var body: some Scene {
        WindowGroup("GameAINet") {
            NavigationSplitView {
                List(selection: Binding<Int?>(get: { selectedTab }, set: { if let value = $0, !recorder.isRecording, !recorder.isWaiting, !player.running, !player.starting, !player.stopping { selectedTab = value } })) {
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
            if selectedTab == 6 { EducationLibrary().frame(maxWidth: .infinity, maxHeight: .infinity) } else if projects.selectedProjectID.isEmpty {
                VStack(spacing: 20) {
                    Image(systemName: "gamecontroller.fill").font(.system(size: 64)).foregroundStyle(.tint)
                    Text("GameAINet").font(.largeTitle.bold())
                    Text("Record gameplay, train a model and let AI take control.").foregroundStyle(.secondary)
                    GlassEffectContainer(spacing: 16) {
                        HStack { Button("New Project…", systemImage: "plus") { projects.promptNew() }.buttonStyle(.glassProminent); Button("Open Project…", systemImage: "folder") { projects.openPanel() }.buttonStyle(.glass) }
                    }
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
            Group {
                switch selectedTab {
                case 1: TrainingView(trainer: trainer, projects: projects, mlp: mlp, selectedTab: $selectedTab)
                case 2: PlayView(player: player, trainer: trainer, projects: projects, recorder: recorder)
                case 4: DetectorBenchmarkView(dataset: trainer.dataset, output: trainer.output, python: trainer.python, confidence: mlp.confidence, busy: busy, monitor: trainer)
                case 3: ArchitectureComparisonView(trainer: trainer, mlp: mlp)
                case 5: ExperimentComparisonView(output: trainer.output)
                case 6: EducationLibrary()
                default: RecorderView(recorder: recorder, projects: projects)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            }
            .environment(\.workspaceSharedControls, [1, 2, 4].contains(selectedTab) ? WorkspaceSharedControlsData(
                source: AnyView(WorkspaceSettingsColumns(expanded: false) {
                    Picker("Area", selection: $recorder.configuration.area) {
                        ForEach(CaptureArea.allCases) { Text($0.rawValue).tag($0) }
                    }
                    HStack {
Picker("Window or display", selection: $recorder.selectedTargetID) {
                        Text("Choose a source").tag("")
                        ForEach(recorder.availableTargets) { Text($0.name).tag($0.id) }
                    }
Button { Task { await recorder.refreshTargets() } } label: { Image(systemName: "arrow.clockwise") }.buttonStyle(.glass).help("Refresh sources")
}
                }.disabled(busy)),
                approach: AnyView(VStack(alignment: .leading, spacing: 3) {
                    Picker("Training approach", selection: $modelMode) {
                    Text("Advanced Vision").tag("vision")
                    Text("Simple Vision").tag("simple")
                    Text("YOLO + MLP").tag("mlp")
                }.pickerStyle(.menu).disabled(busy)
                    // Training run settings are hidden in the student edition; only preprocessing is exposed.
                }),
                keyboard: selectedTab == 4 ? nil : AnyView(VStack(alignment: .leading, spacing: 6) {
                    Toggle("Allow simultaneous keys", isOn: $simultaneous)
                    Toggle("Include no-key class", isOn: $includeNone).disabled(simultaneous)
                }.disabled(busy).help("Use the same keyboard settings as the trained checkpoint during playback."))
            ) : nil)
            .background { WorkspaceBackground() }
            .environment(\.workspaceScreenshot, workspaceScreenshot)
            .environment(\.workspaceSearchQuery, searchEnabled ? searchQuery : "")
            .toolbar {
                ToolbarItem(placement: .navigation) {
                    Menu {
                        Button("New Project…") { projects.promptNew() }
                        Button("Open Project…") { projects.openPanel() }
                        ForEach(projects.projects) { p in
                            Button(p.name) { projects.open(p.root) }
                        }
                        Divider()
                        Button("Close Project") { projects.selectedProjectID = "" }
                        Button("Project Management…") { openManagement() }
                    } label: {
                        Label(projects.project(id: projects.selectedProjectID)?.name ?? "Projects", systemImage: "folder")
                            .labelStyle(.titleAndIcon)
                            .font(.title3.bold())
                            .foregroundStyle(.primary)
                    }.tint(.primary).disabled(busy)
                }
                ToolbarItem(placement: .primaryAction) {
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
            .onAppear { installSearchMonitor() }
            .onDisappear { if let searchMonitor { NSEvent.removeMonitor(searchMonitor) }; searchMonitor = nil }
            .task(id: projects.selectedProjectID) {
                let root = projects.project(id: projects.selectedProjectID)?.destinationPath
                let latest = await Task.detached(priority: .utility) { Self.randomRecentScreenshot(in: root) }.value
                guard !Task.isCancelled else { return }
                withAnimation(.smooth(duration: 0.4)) { workspaceScreenshot = latest.flatMap { NSImage(contentsOf: $0) } }
            }
            .tint(WorkspacePalette.color(for: selectedTab))
            .environment(\.workspaceAccent, WorkspacePalette.color(for: selectedTab))
            .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
            }
            // Reserve the full-size 8 × 4 lattice, workspace padding, detail padding,
            // maximum sidebar width and space for the split divider/header.
            .frame(minWidth: 8 * 144 + 2 * 18 + 2 * 12 + 260 + 8,
                   minHeight: 4 * 144 + 2 * 18 + 2 * 12 + 110)
            .task { await recorder.refreshTargets() }
            .onChange(of: recorder.configuration.area) {  Task { await recorder.refreshTargets() } }
            .onChange(of: recorder.selectedTargetID) { _, id in player.selectedTargetID = id }
            .onChange(of: recorder.configuration) { _, config in
                if let p = projects.project(id: projects.selectedProjectID) { projects.save(id: p.id, name: p.name, configuration: config, destination: URL(fileURLWithPath: p.destinationPath)) }
            }
            .onChange(of: projects.selectedProjectID) {  applyProject() }
            .onAppear { applyProject() }
            .onAppear {
                NSApplication.shared.setActivationPolicy(.regular)
                NSApplication.shared.activate(ignoringOtherApps: true)
            }
            .background(WindowCloseObserver {
                trainer.stopForWindowClose()
                mlp.stopForWindowClose()
                Task { await player.stop() }
            })
        }
        .windowResizability(.contentSize)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Project…") { projects.promptNew() }.keyboardShortcut("n").disabled(busy)
                Button("Open Project…") { projects.openPanel() }.keyboardShortcut("o").disabled(busy)
                Menu("Open Recent") {
                    ForEach(projects.projects) { p in Button(p.name) { projects.open(p.root) } }
                }.disabled(busy)
                Button("Close Project") { projects.selectedProjectID = "" }.disabled(busy)
                Divider()
                Button("Project Management…") { openManagement() }.disabled(busy)
            }
        }
    }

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

    private var busy: Bool { recorder.isRecording || recorder.isWaiting || trainer.running || mlp.running || player.running || player.starting || player.stopping }
    private func applyProject() {
        guard let p = projects.project(id: projects.selectedProjectID) else { trainer.dataset = ""; trainer.output = ""; return }
        recorder.configuration = p.configuration
        trainer.dataset = p.destinationPath
        trainer.output = p.checkpointPath
        Task { await recorder.refreshTargets() }
    }

    private func openManagement() {
        let window = NSWindow(contentViewController: NSHostingController(rootView: ProjectManagementView(store: projects)))
        window.title = "Project Management"
        window.isReleasedWhenClosed = false
        window.makeKeyAndOrderFront(nil)
    }
}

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

private struct ExperimentComparisonView: View {
    let output: String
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
    private func reload() {
        guard !output.isEmpty else { histories = []; return }
        histories = [("advanced", "Advanced Vision"), ("simple", "Simple Vision"), ("mlp", "YOLO + MLP")].map { folder, title in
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
    private func number(_ v: Double?) -> String { v.map { String(format: "%.6g", $0) } ?? "—" }
    var body: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                WorkspaceHeading(title: "Experiments", subtitle: "Compare training results", icon: "chart.xyaxis.line", trailing: AnyView(Button("Refresh", systemImage: "arrow.clockwise") { reload() }.buttonStyle(.glass)))
            GlassEffectContainer(spacing: 12) {
            WorkspaceMosaic(viewport: viewport.size) {
                Group {
                    ForEach(histories) { h in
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
                    ForEach(histories) { h in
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
                    ForEach(histories) { h in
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
                    ForEach(histories) { h in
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
