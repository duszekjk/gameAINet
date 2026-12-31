import SwiftUI
import Combine
import Charts
#if os(macOS)
import AppKit
#endif

// Canonical training workspace on all Apple platforms; the backend is platform-specific.
struct TrainingView: View {
#if os(macOS)
    @ObservedObject var trainer: TrainingController
#else
    @ObservedObject var trainer: MobileTrainingSettings
#endif
    var session: ProjectSessionBindings = .local
    @ObservedObject var projects: ProjectStore
#if os(macOS)
    @ObservedObject var mlp: MLPTrainingController
#else
    @ObservedObject var mlp: MobileClassifierSettings
#endif
    // Only implemented backends are selectable. Keep the existing Python route intact.
    @AppStorage("GameAINet.training.backend") private var trainingBackend = "pytorch"
    private var nativeMLXAvailable: Bool {
#if os(macOS) && canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
        return (activeMode == "mlp" || activeMode == "simple") && !session.isRemote
#else
        return false
#endif
    }
    private var backendSelector: some View {
        Menu {
            Button {
                trainingBackend = "pytorch"
            } label: {
                if trainingBackend != "mlx" || !nativeMLXAvailable {
                    Label("PyTorch (Python)", systemImage: "checkmark")
                } else {
                    Text("PyTorch (Python)")
                }
            }
            Button {
                trainingBackend = "mlx"
            } label: {
                if trainingBackend == "mlx" && nativeMLXAvailable {
                    Label("MLX (Swift) — experimental", systemImage: "checkmark")
                } else {
                    Text("MLX (Swift) — experimental")
                }
            }
            .disabled(!nativeMLXAvailable)
            Button("TensorFlow — planned") {}.disabled(true)
        } label: {
            Label(trainingBackend == "mlx" && nativeMLXAvailable ? "Backend: MLX (Swift)" : "Backend: PyTorch", systemImage: "cpu")
                .font(.subheadline)
        }
        .disabled(isTraining || session.isRemote)
    }

    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
    private var selectedProjectID: String { projects.selectedProjectID }
    @State private var learningRateText = ""
    @State private var stateClipText = ""
    @State private var keyboardCount = 0
    @State private var showGallery = false
    @State private var showEpochSignal = false
    @State private var galleryPhase = "train"
    @Binding var selectedTab: Int
    @State private var summaryMode: String? = nil
    @State private var selectedDetectionPreview: String?
    @State private var previewExportError: String?
    private var activeMode: String { session.string("training.mode", fallback: modelMode) }
    private var advancedRunning: Bool {
#if os(macOS)
        session.bool("training.running", fallback: trainer.running)
#else
        session.bool("training.running", fallback: false)
#endif
    }
    private var classifierRunning: Bool {
#if os(macOS)
        session.bool("training.classifier.running", fallback: mlp.running)
#else
        session.bool("training.classifier.running", fallback: false)
#endif
    }
    private var isTraining: Bool { advancedRunning || classifierRunning }
    private var remotePreprocessing: Bool {
#if os(macOS)
        classifierRunning && session.string("training.classifier.phase", fallback: mlp.phase) == "preprocess"
#else
        classifierRunning && session.string("training.classifier.phase", fallback: "") == "preprocess"
#endif
    }
    private var datasetPath: String {
#if os(macOS)
        session.string("training.dataset", fallback: trainer.dataset)
#else
        session.string("training.dataset", fallback: projects.project(id: projects.selectedProjectID)?.destinationPath ?? "")
#endif
    }
    private var outputPath: String {
#if os(macOS)
        session.string("training.output", fallback: trainer.output)
#else
        session.string("training.output", fallback: projects.project(id: projects.selectedProjectID)?.checkpointPath ?? "")
#endif
    }
    private var workspaceStatus: String {
        if session.isRemote { return dashboard.status }
#if os(macOS)
        return trainer.dataset.isEmpty || trainer.output.isEmpty ? "Select dataset and checkpoints" : (modelMode == "vision" ? trainer.status : mlp.status)
#else
        return "Training execution unavailable on this device"
#endif
    }
    private var hostCanTrain: Bool {
#if os(macOS)
        return !session.isMobileHost
#else
        return session.isRemote && session.hostPlatform == .mac
#endif
    }
    private var remoteHostBusy: Bool { session.isRemote && session.bool("host.busy", fallback: true) }
    private func startTraining() {
#if os(macOS)
        session.action("training.start") { trainer.start() }
#else
        session.action("training.start") {}
#endif
    }
    private func stopTraining() {
#if os(macOS)
        session.action("training.stop") { if mlp.running { mlp.stop() } else { trainer.stop() } }
#else
        session.action("training.stop") {}
#endif
    }
    private var localInferenceMedianMs: Double? {
#if os(macOS)
        trainer.inferenceMedianMs
#else
        nil
#endif
    }
    private var localInferenceP95Ms: Double? {
#if os(macOS)
        trainer.inferenceP95Ms
#else
        nil
#endif
    }
#if os(macOS)
    private var summaryCheckpoint: String {
        let folder = URL(fileURLWithPath: trainer.output)
        let mode = summaryMode ?? modelMode
        return folder.appendingPathComponent(mode == "vision" ? "advanced" : mode).appendingPathComponent("best.pt").path
    }
#endif

    var body: some View {
        VStack(spacing: 0) {
#if os(macOS)
            if !session.isRemote {
                HStack {
                    Spacer()
                    if isTraining {
                        Label(trainingBackend == "mlx" && nativeMLXAvailable ? "Training backend: MLX (Native)" : "Training backend: PyTorch (Python)", systemImage: "cpu")
                            .font(.subheadline)
                    } else if activeMode == "vision" {
                        backendSelector
                    }
                }
                .padding(.horizontal)
                .padding(.vertical, 6)
            }
#endif
            Group {
                if remotePreprocessing {
                    preprocessingDashboard
                } else if isTraining || summaryMode != nil {
                    trainingDashboard
                } else if activeMode == "simple" {
                    MLPTrainingView(openEpochSignal: { showEpochSignal = true }, controller: mlp,
                        trainer: trainer, session: session, simple: true,
                        mobileDataset: datasetPath, mobileOutput: outputPath)
                } else if activeMode == "mlp" {
                    MLPTrainingView(openEpochSignal: { showEpochSignal = true }, controller: mlp,
                        trainer: trainer, session: session, simple: false,
                        mobileDataset: datasetPath, mobileOutput: outputPath)
                } else if advancedRunning {
                    trainingDashboard
                } else {
                    configurationForm
                }
            }
        }
#if os(macOS)
        .onChange(of: trainer.running) { _, running in
            if running && !session.isRemote { summaryMode = "vision" }
        }
        .onChange(of: mlp.running) { _, running in
            if running && !session.isRemote { summaryMode = modelMode }
            else if mlp.currentEpoch == 0 { summaryMode = nil }
        }
#endif
        .onChange(of: isTraining) { wasRunning, nowRunning in
            if session.isRemote && wasRunning && !nowRunning {
                summaryMode = dashboard.points.isEmpty ? nil : activeMode
            }
        }
        .onChange(of: modelMode) {  if !isTraining { summaryMode = nil } }
        .onChange(of: selectedProjectID) {  if !isTraining { summaryMode = nil } }
#if os(macOS)
        .sheet(isPresented: $showEpochSignal) {
            VStack(alignment: .leading, spacing: 16) {
                HStack { Text("EpochSignal · remote training monitor").font(.title2.bold()); Spacer(); Button("Done") { showEpochSignal = false }.buttonStyle(.glassProminent).controlSize(.large) }
                Link(destination: URL(string: "https://github.com/duszekjk/EpochSignal")!) {
                    Label("EpochSignal on GitHub", systemImage: "arrow.up.right.square")
                }
                Form {
                    Section("Connection and experiment identity") {
                    TextField("Server URL (HTTPS)", text: $trainer.epochSignalURL)
                        .textFieldStyle(.roundedBorder)
                    if let project = projects.project(id: selectedProjectID) {
                        LabeledContent("Project slug", value: Self.epochSignalSlug(project.name))
                    } else {
                        TextField("Project slug", text: $trainer.epochSignalProject)
                            .textFieldStyle(.roundedBorder)
                    }
                    TextField("Version slug (blank = output folder name)", text: $trainer.epochSignalVersion)
                        .textFieldStyle(.roundedBorder)
                    SecureField("Upload token", text: $trainer.epochSignalToken)
                        .textFieldStyle(.roundedBorder)
                        
                    Button("Test EpochSignal connection") {
                        let slug = projects.project(id: selectedProjectID).map { Self.epochSignalSlug($0.name) } ?? trainer.epochSignalProject
                        Task { await trainer.testEpochSignalConnection(project: slug) }
                    }
                    .disabled(trainer.epochSignalURL.isEmpty || trainer.epochSignalToken.isEmpty)
                    Text(trainer.epochSignalConnectionStatus)
                        .font(.caption).foregroundStyle(.secondary)
                    Text("The saved token is passed to the training process through its environment. Uploads are asynchronous and optional.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                }.formStyle(.grouped)
            }.padding(20).frame(minWidth: 620, minHeight: 420)
        }
        .sheet(isPresented: $showGallery) { previewGallery }
        .sheet(isPresented: Binding(get: { selectedDetectionPreview != nil }, set: { if !$0 { selectedDetectionPreview = nil } })) {
            VStack {
                if let path = selectedDetectionPreview, let image = NSImage(contentsOfFile: path) {
                    Image(nsImage: image).resizable().scaledToFit().frame(maxWidth: .infinity, maxHeight: .infinity)
                        .onDrag { NSItemProvider(contentsOf: URL(fileURLWithPath: path)) ?? NSItemProvider(object: image) }
                    HStack {
                        Button("Save as…") { saveDetectionPreview(path) }
                        ShareLink(item: URL(fileURLWithPath: path))
                        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }
                        Spacer()
                        Button("Close") { selectedDetectionPreview = nil }.keyboardShortcut(.cancelAction)
                    }
                    if let previewExportError { Text(previewExportError).foregroundStyle(.red) }
                }
            }.padding().frame(minWidth: 850, minHeight: 600)
        }
        .onAppear {
            if session.isRemote { return }
            learningRateText = String(trainer.learningRate)
            stateClipText = String(trainer.stateClip)
            applyActiveProject()
            trainer.restoreMetrics()
        }
        .onChange(of: trainer.output) { _, path in
            if !session.isRemote { trainer.restoreMetrics() }

        }
        .onChange(of: selectedProjectID) { _, id in
            if !session.isRemote { applyActiveProject() }
        }
#endif
    }

    private var maximumCacheGiB: Double {
#if os(macOS)
        session.doubleValue("host.maximumCacheGiB", fallback: TrainingController.maximumCacheGiB)
#else
        session.doubleValue("host.maximumCacheGiB", fallback: 0)
#endif
    }

    private var configurationForm: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                WorkspaceHeading(title: "Training studio", subtitle: "Configure and train gameplay models", icon: "brain.head.profile", status: workspaceStatus, running: isTraining)
                GlassEffectContainer(spacing: 12) {
                    WorkspaceMosaic(viewport: viewport.size) {
                        WorkspaceSharedControls()
#if os(macOS)
                        TrainingSpeedometerPanel(dataset: session.isRemote ? "" : trainer.dataset).workspaceCell(.tiny)
                        WorkspaceAction(title: "EpochSignal", icon: "antenna.radiowaves.left.and.right") { showEpochSignal = true }.disabled(session.isRemote).workspaceCell(.tiny)
#endif
            if !advancedRunning {
                WorkspaceAction(title: "Start training", icon: "play.fill") { startTraining() }.disabled(!hostCanTrain || remoteHostBusy || (!session.isRemote && (datasetPath.isEmpty || outputPath.isEmpty)) || isTraining).workspaceCell(.tiny)
                WorkspacePanel(title: "Dataset and checkpoints", icon: "folder", compact: true) {
                    if session.isRemote {
                        LabeledContent("Dataset", value: session.string("training.dataset", fallback: ""))
                        LabeledContent("Checkpoints", value: session.string("training.output", fallback: ""))
                    } else {
#if os(macOS)
                        TrainingDirectoryRow(title: "Dataset", path: $trainer.dataset)
                        TrainingDirectoryRow(title: "Checkpoints", path: $trainer.output)
#else
                        LabeledContent("Dataset", value: datasetPath)
                        LabeledContent("Checkpoints", value: outputPath)
#endif
                    }
                }.workspaceCell(.small)
                if session.isRemote || !datasetPath.isEmpty {
                    WorkspacePanel(title: "", icon: "keyboard", compact: true) {
                        
                        if session.bool("training.resume", fallback: trainer.resumeTraining) || session.string("training.initializationMode", fallback: trainer.initializationMode) == "full" {
                            Label("Keyboard vocabulary locked", systemImage: "lock.fill").font(.caption).foregroundStyle(.secondary)
                        }
                        if session.isRemote {
                            SharedRemoteKeySelectionPanel(session: session, field: "training.advanced.keys", choicesField: "training.keyboardVocabulary", selection: session.keySelection($trainer.selectedAdvancedKeys, field: "training.advanced.keys"))
                        } else {
#if os(macOS)
                            KeyboardSelectionView(directory: trainer.dataset, selection: session.keySelection($trainer.selectedAdvancedKeys, field: "training.advanced.keys"), selectionDataset: $trainer.advancedSelectionDataset, onCount: { keyboardCount = $0 })
                                .disabled(trainer.resumeTraining || trainer.initializationMode == "full")
#else
                            Text("Keyboard vocabulary is configured on the training host.").font(.caption).foregroundStyle(.secondary)
#endif
                        }
                    }.workspaceCell(.keyboard(count: session.isRemote ? session.objects("training.keyboardVocabulary").count : keyboardCount))
#if os(macOS)
                    if !session.isRemote {
                        WorkspacePanel(title: "", icon: "chart.xyaxis.line") {
                            InputFrequencyChart(directory: URL(fileURLWithPath: trainer.dataset), selectedKeys: modelMode == "simple" ? mlp.selectedSimpleKeys : (modelMode == "mlp" ? Set(mlp.keys.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }) : nil), compact: true)
                        }.workspaceCell(.medium)
                    }
#endif
                    if session.isRemote && !dashboard.keys.isEmpty {
                        WorkspacePanel(title: "Input event frequencies", icon: "chart.xyaxis.line", kind: .chart) {
                            SharedDashboardDistribution(keys: dashboard.keys, series: dashboard.distributions)
                        }.workspaceCell(.medium)
                    }
                }
                SharedTrainingArchitecturePanel(backbone: session.text($trainer.backbone, field: "training.backbone"), initializationMode: session.text($trainer.initializationMode, field: "training.initializationMode"), resumeTraining: session.toggle($trainer.resumeTraining, field: "training.resume"), initializationCheckpoint: session.text($trainer.initializationCheckpoint, field: "training.initializationCheckpoint"), fusionWidth: session.integer($trainer.fusionWidth, field: "training.fusionWidth"), actionWidth: session.integer($trainer.actionWidth, field: "training.actionWidth"), summaryWidth: session.integer($trainer.summaryWidth, field: "training.summaryWidth"), predictFutureFrames: session.toggle($trainer.predictFutureFrames, field: "training.predictFutureFrames"), futureDiversityWeight: session.number($trainer.futureDiversityWeight, field: "training.futureDiversityWeight"), futureDiversityThreshold: session.number($trainer.futureDiversityThreshold, field: "training.futureDiversityThreshold"), futureDiversityPixels: session.integer($trainer.futureDiversityPixels, field: "training.futureDiversityPixels"), mouseMode: session.text($trainer.mouseMode, field: "training.mouseMode"), canChooseCheckpoint: !session.isRemote && hostCanTrain, chooseCheckpoint: { chooseInitializationCheckpoint() })
                SharedTrainingDropoutPanel(currentFrameDropout: session.number($trainer.currentFrameDropout, field: "training.currentFrameDropout"), controlHistoryDropout: session.number($trainer.controlHistoryDropout, field: "training.controlHistoryDropout"))
                SharedTrainingAugmentationPanel(colorAugmentation: session.toggle($trainer.colorAugmentation, field: "training.colorAugmentation"), brightnessAugmentation: session.number($trainer.brightnessAugmentation, field: "training.brightnessAugmentation"), contrastAugmentation: session.number($trainer.contrastAugmentation, field: "training.contrastAugmentation"), saturationAugmentation: session.number($trainer.saturationAugmentation, field: "training.saturationAugmentation"), sharpnessAugmentation: session.number($trainer.sharpnessAugmentation, field: "training.sharpnessAugmentation"), hueAugmentation: session.number($trainer.hueAugmentation, field: "training.hueAugmentation"), dataset: session.isRemote ? "" : datasetPath, flipProbability: session.number($trainer.flipProbability, field: "training.flipProbability"), flipLeft: session.text($trainer.flipLeft, field: "training.flipLeft"), flipRight: session.text($trainer.flipRight, field: "training.flipRight"))
                WorkspacePanel(title: "Target model quality", icon: "brain.head.profile", infoTopic: "quality", compact: true) {
                    WorkspaceLabeledPicker("Metric", selection: session.text($trainer.qualityMetric, field: "training.qualityMetric")) {
                        Text("Unweighted MSE").tag("mse")
                        Text("Weighted loss").tag("weighted")
                    }
                    HStack {
                        Text("Good enough when loss ≤")
                        TextField("Target loss", value: session.number($trainer.qualityTarget, field: "training.qualityTarget"), format: .number)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 110)
                    }
                }.workspaceCell(.small)
                WorkspacePanel(title: "Recurrent state", icon: "slider.horizontal.3", infoTopic: "gru", compact: true) {
                    HStack {
                        Text("Recurrent input clip (±)")
                        TextField("1.0", value: session.number($trainer.stateClip, field: "training.stateClip"), format: .number)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 100)
                    }
                    }.workspaceCell(.small)
                SharedTrainingLossPanel(lossMode: session.text($trainer.lossMode, field: "training.lossMode"), actionLossScale: session.number($trainer.actionLossScale, field: "training.actionLossScale"), mouseLossScale: session.number($trainer.mouseLossScale, field: "training.mouseLossScale"))
                SharedTrainingBatchPanels(resumeTraining: session.toggle($trainer.resumeTraining, field: "training.resume"), epochs: session.integer($trainer.epochs, field: "training.epochs"), batchSize: session.integer($trainer.batchSize, field: "training.batchSize"), videoStreams: session.integer($trainer.videoStreams, field: "training.videoStreams"), tbpttFrames: session.integer($trainer.tbpttFrames, field: "training.tbpttFrames"))
                SharedCachePrefetchPanel(total: session.number($trainer.totalCacheGiB, field: "training.totalCacheGiB"), validation: session.number($trainer.validationCacheGiB, field: "training.validationCacheGiB"), workers: session.integer($trainer.prefetchWorkers, field: "training.prefetchWorkers"), steps: session.integer($trainer.prefetchSteps, field: "training.prefetchSteps"), maximum: maximumCacheGiB)
                WorkspacePanel(title: "Profiling and gradients", icon: "slider.horizontal.3", infoTopic: "gradient-accumulation", compact: true) {
                    Stepper("Profiling steps: \(trainer.profileSteps)", value: session.integer($trainer.profileSteps, field: "training.profileSteps"), in: 0...64)
                    Stepper("Gradient accumulation frames: \(trainer.sequenceLength)", value: session.integer($trainer.sequenceLength, field: "training.sequenceLength"), in: 2...32)
                    }.workspaceCell(.small)
                SharedTrainingOptimizerPanel(learningRate: session.number($trainer.learningRate, field: "training.learningRate"), learningRateText: $learningRateText, python: $trainer.python, showsPython: !session.isRemote)


            }
#if os(macOS)
            if !session.isRemote && !trainer.galleryPreviews.isEmpty {
                WorkspacePanel(title: "Preview gallery", icon: "photo") {
                    Button("Open full-screen gallery (\(trainer.galleryPreviews.count) samples)") {
                        showGallery = true
                    }
                }.workspaceCell(.small)
            }
            if !session.isRemote, let trainInput = trainer.trainingPreviewInput, let trainPredicted = trainer.trainingPreviewPredicted, let trainDifference = trainer.trainingPreviewDifference {
                WorkspacePanel(title: "Training future-frame preview", icon: "photo", infoTopic: "future") {
                    Text("Training sample · input, predicted future frames, and 2× absolute RGB difference.")
                        .font(.caption).foregroundStyle(.secondary)
                    futurePreview(input: trainInput, predicted: trainPredicted, difference: trainDifference)
                }.workspaceCell(.large)
            }
            if !session.isRemote, let input = trainer.previewInput, let predicted = trainer.previewPredicted, let difference = trainer.previewDifference {
                WorkspacePanel(title: "Validation future-frame preview", icon: "photo") {
                    Text("Validation sample · input, predicted future frames, and 2× absolute RGB difference.")
                        .font(.caption).foregroundStyle(.secondary)
                    futurePreview(input: input, predicted: predicted, difference: difference)
                }.workspaceCell(.large)
            }
#endif
            WorkspacePanel(title: "Inference latency (batch 1)", icon: "clock", infoTopic: "latency") {
                if let median = session.optionalNumber("training.inferenceMedianMs", local: localInferenceMedianMs), let p95 = session.optionalNumber("training.inferenceP95Ms", local: localInferenceP95Ms) {
                    Text("Median: \(median.formatted(.number.precision(.fractionLength(1)))) ms · P95: \(p95.formatted(.number.precision(.fractionLength(1)))) ms")
                        .monospacedDigit()
                    Text("Model forward pass on the training device, measured after each epoch with GPU synchronization. Excludes screenshot capture, image decoding and keyboard injection.")
                        .font(.caption).foregroundStyle(.secondary)
                } else {
                    Text("Measured after the first epoch.").foregroundStyle(.secondary)
                }
            }.workspaceCell(.small)
            trainingLossCard.workspaceCell(.large)
            if !dashboard.classification {
                actionLossCard.workspaceCell(.large)
                mouseLossCard.workspaceCell(.large)
                mseCard.workspaceCell(.large)
            }
            WorkspacePanel(title: "Process output", icon: "slider.horizontal.3") {
                HStack {
                    Text(dashboard.status).foregroundStyle(.secondary)
                    Spacer()
                    Button("Copy all logs") {
#if os(macOS)
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(dashboard.logs.joined(separator: "\n"), forType: .string)
#else
                        UIPasteboard.general.string = dashboard.logs.joined(separator: "\n")
#endif
                    }
                    .disabled(dashboard.logs.isEmpty)
                }
                ScrollView {
                    Text(dashboard.logs.joined(separator: "\n"))
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(minHeight: 160, maxHeight: 300)
            }.workspaceCell(.large)
        }
        }
        }
        }

    }

    private var dashboard: DashboardMetrics {
        if session.isRemote { return remoteDashboardMetrics(session: session, activeMode: activeMode) }
#if os(macOS)
        if mlp.running || (!trainer.running && summaryMode != nil && summaryMode != "vision") {
            return DashboardMetrics(status: mlp.status, epoch: mlp.currentEpoch, epochs: mlp.targetEpoch,
                phase: mlp.phase, phaseProgress: mlp.phaseProgress, overallProgress: mlp.progress,
                epochETA: mlp.epochETA, totalETA: mlp.totalETA,
                points: mlp.points.map { DashboardEpoch(epoch: $0.epoch, train: $0.train, validation: $0.validation, accuracy: $0.accuracy) },
                keys: mlp.distributionKeys, distributions: mlp.distributions, logs: mlp.lines,
                detectionPreviews: mlp.previews, classification: true)
        }
        return DashboardMetrics(status: trainer.status, epoch: trainer.currentEpoch, epochs: trainer.targetEpoch,
            phase: trainer.phase, phaseProgress: trainer.phaseProgress, overallProgress: trainer.overallProgress,
            epochETA: trainer.epochETA, totalETA: trainer.totalETA,
            points: trainer.points.map { DashboardEpoch(epoch: $0.epoch, train: $0.train, validation: $0.validation,
                keyboard: $0.keyboard, mouse: $0.mouse, trainKeyboard: $0.trainKeyboard, trainMouse: $0.trainMouse,
                trainMSE: $0.trainMSE, validationMSE: $0.validationMSE) },
            keys: trainer.distributionKeys, distributions: trainer.distributions, logs: trainer.logLines,
            detectionPreviews: [], classification: false)
#else
        return remoteDashboardMetrics(session: session, activeMode: activeMode)
#endif
    }

    private var preprocessingDashboard: some View {
#if os(macOS)
        SharedPreprocessingDashboard(data: dashboard,
            completed: session.integerValue("training.classifier.preprocessCompleted", fallback: mlp.preprocessCompleted),
            total: session.integerValue("training.classifier.preprocessTotal", fallback: mlp.preprocessTotal),
            fps: session.doubleValue("training.classifier.preprocessFPS", fallback: mlp.preprocessFPS),
            eta: session.optionalNumber("training.classifier.preprocessETA", local: mlp.preprocessETA),
            elapsed: session.optionalNumber("training.classifier.preprocessElapsed", local: mlp.preprocessElapsed),
            stop: { session.action("training.stop") { mlp.stop() } },
            gallery: { if !session.isRemote && !mlp.previews.isEmpty { detectionGallery(mlp.previews).workspaceCell(.large) } })
#else
        SharedPreprocessingDashboard(data: dashboard,
            completed: session.integerValue("training.classifier.preprocessCompleted", fallback: 0),
            total: session.integerValue("training.classifier.preprocessTotal", fallback: 0),
            fps: session.doubleValue("training.classifier.preprocessFPS", fallback: 0),
            eta: session.optionalNumber("training.classifier.preprocessETA"),
            elapsed: session.optionalNumber("training.classifier.preprocessElapsed"),
            stop: { stopTraining() }, gallery: { EmptyView() })
#endif
    }

#if os(macOS)
    private func saveDetectionPreview(_ path: String) {
        let source = URL(fileURLWithPath: path)
        let panel = NSSavePanel()
        panel.nameFieldStringValue = source.lastPathComponent
        guard panel.runModal() == .OK, let destination = panel.url else { return }
        do {
            if source.standardizedFileURL != destination.standardizedFileURL {
                try Data(contentsOf: source).write(to: destination, options: .atomic)
            }
            previewExportError = nil
        } catch { previewExportError = error.localizedDescription }
    }

    private func detectionGallery(_ paths: [String]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("YOLO detection examples · \(paths.count)").font(.headline)
            Text("Click any image to enlarge.").font(.caption).foregroundStyle(.secondary)
            ScrollView(.horizontal) {
                LazyHStack(spacing: 12) {
                    ForEach(paths, id: \.self) { path in
                        Button { selectedDetectionPreview = path } label: {
                            if let image = NSImage(contentsOfFile: path) {
                                Image(nsImage: image).resizable().scaledToFit().frame(height: 480)
                            }
                        }.buttonStyle(.plain)
                        .onDrag { NSItemProvider(contentsOf: URL(fileURLWithPath: path)) ?? NSItemProvider(object: URL(fileURLWithPath: path) as NSURL) }
                        .contextMenu {
                            Button("Save as…") { saveDetectionPreview(path) }
                            ShareLink(item: URL(fileURLWithPath: path))
                            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }
                        }
                    }
                }
            }.frame(height: 490)
            if let previewExportError { Text(previewExportError).foregroundStyle(.red) }
        }.padding(12).glassEffect(in: .rect(cornerRadius: 20))
    }

#endif
    private var trainingDashboard: some View {
#if os(macOS)
        let data = dashboard
        return SharedTrainingDashboard(dashboard: data, isTraining: isTraining,
            canPlay: !data.points.isEmpty && (session.isRemote || FileManager.default.fileExists(atPath: summaryCheckpoint)),
            stop: { session.action("training.stop") { if mlp.running { mlp.stop() } else { trainer.stop() } } },
            back: { summaryMode = nil }, play: { selectedTab = 2 },
            preview: { previewCard }, quality: { qualityCard }, extras: {
                    if !session.isRemote && data.classification, let path = mlp.predictionPreview, let image = NSImage(contentsOfFile: path) {
                        chartCard(modelMode == "simple" ? "Simple Vision · recorded vs predicted keyboard state" : "YOLO · recorded vs predicted keyboard state") {
                            Image(nsImage: image).resizable().scaledToFit()
                        }.workspaceCell(.large)
                    }
                    if !data.detectionPreviews.isEmpty { detectionGallery(data.detectionPreviews).workspaceCell(.large) }
                    if !session.isRemote && !trainer.dataset.isEmpty {
                        chartCard("Input event frequencies") {
                            ScrollView(.vertical) {
                                InputFrequencyChart(directory: URL(fileURLWithPath: trainer.dataset), selectedKeys: modelMode == "simple" ? mlp.selectedSimpleKeys : (modelMode == "mlp" ? Set(mlp.keys.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }) : nil), showsTitle: false)
                            }
                        }.workspaceCell(.large)
                    }

            })
#else
        SharedTrainingDashboard(dashboard: dashboard, isTraining: isTraining,
            canPlay: !dashboard.points.isEmpty,
            stop: { stopTraining() }, back: { summaryMode = nil }, play: { selectedTab = 2 },
            preview: { EmptyView() },
            quality: {
                WorkspacePanel(title: "Target quality", icon: "target", compact: true) {
                    Text("Goal ≤ \(session.doubleValue("training.qualityTarget", fallback: trainer.qualityTarget))")
                    Text(session.string("training.qualityMetric", fallback: trainer.qualityMetric))
                }
            }, extras: { EmptyView() })
#endif
    }

    private func progressCard(_ title: String, progress: Double, subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.headline)
                Text(subtitle).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                Spacer()
                Text("\(Int(progress * 100))%").monospacedDigit()
            }
            ProgressView(value: max(0, min(1, progress.isFinite ? progress : 0)))
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        .glassEffect(in: .rect(cornerRadius: 16))
    }

    private func chartCard<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.title3.weight(.semibold))
            content().frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(18)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .glassEffect(in: .rect(cornerRadius: 24))
    }

    private var latestMetricsCard: some View {
        WorkspacePanel(title: "Latest completed epoch · exact metrics", icon: "chart.bar", compact: true) {
            if let p = dashboard.points.last {
                LazyVGrid(columns: Array(repeating: GridItem(.flexible()), count: 3), alignment: .leading, spacing: 2) {
                    metricValue("Training loss", p.train)
                    metricValue("Validation loss", p.validation)
                    if let accuracy = p.accuracy { metricValue("Validation key accuracy (%)", accuracy * 100) }
                    if let value = p.trainMSE { metricValue("Train MSE", value) }
                    if let value = p.validationMSE { metricValue("Validation MSE", value) }
                    if let value = p.trainKeyboard { metricValue("Keyboard · train", value) }
                    if let value = p.keyboard { metricValue("Keyboard · validation", value) }
                    if let value = p.trainMouse { metricValue("Mouse · train", value) }
                    if let value = p.mouse { metricValue("Mouse · validation", value) }
                }
            } else { Text("Exact losses available after the first completed epoch").foregroundStyle(.secondary) }
        }
    }

    private func metricValue(_ name: String, _ value: Double?) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(name).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
            Text(value.map { String(format: "%.6g", $0) } ?? "—")
                .font(.system(.callout, design: .monospaced).weight(.semibold))
                .lineLimit(1).minimumScaleFactor(0.7)
                .textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var trainingLossCard: some View {
        chartCard(dashboard.classification ? "Classification loss" : "Weighted objective") {
            EpochMetricChart(points: dashboard.points, training: { $0.train }, validation: { $0.validation }, unit: "Loss")
        }
    }
    private var classifierAccuracyCard: some View {
        chartCard("Keyboard accuracy · validation") {
            EpochMetricChart(points: dashboard.points, training: { _ in nil }, validation: { $0.accuracy.map { $0 * 100 } }, unit: "Accuracy (%)", percentage: true)
        }
    }
    private var actionLossCard: some View {
        chartCard("Keyboard loss") {
            EpochMetricChart(points: dashboard.points, training: { $0.trainKeyboard }, validation: { $0.keyboard }, unit: "Loss")
        }
    }
    private var mouseLossCard: some View {
        chartCard("Mouse loss") {
            EpochMetricChart(points: dashboard.points, training: { $0.trainMouse }, validation: { $0.mouse }, unit: "Loss")
        }
    }
    private var mseCard: some View {
        chartCard("Unweighted MSE · diagnostic") {
            EpochMetricChart(points: dashboard.points, training: { $0.trainMSE }, validation: { $0.validationMSE }, unit: "MSE")
        }
    }

#if os(macOS)
    private var previewCard: some View {
        chartCard("Future-frame preview") {
            VStack(spacing: 6) {
                if !session.isRemote,
                   let input = trainer.previewInput, let predicted = trainer.previewPredicted,
                   let difference = trainer.previewDifference {
                    HStack(spacing: 6) {
                        Image(nsImage: input).resizable().aspectRatio(contentMode: .fit)
                        Image(nsImage: predicted).resizable().aspectRatio(contentMode: .fit)
                        Image(nsImage: difference).resizable().aspectRatio(contentMode: .fit)
                    }
                    .frame(maxHeight: .infinity)
                } else {
                    Text("No preview available").foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                HStack {
                    if let median = session.optionalNumber("training.inferenceMedianMs", local: trainer.inferenceMedianMs),
                       let p95 = session.optionalNumber("training.inferenceP95Ms", local: trainer.inferenceP95Ms) {
                        Text(String(format: "Inference: %.1f ms median · %.1f ms P95", median, p95))
                    } else {
                        Text("Inference benchmark pending")
                    }
                    Spacer()
                    if !session.isRemote && !trainer.galleryPreviews.isEmpty {
                        Button("Gallery") { showGallery = true }
                    }
                }
                .font(.caption)
            }
        }
    }

    private var qualityCard: some View {
        WorkspacePanel(title: "Target quality", icon: "target", compact: true) {
            let goal = session.doubleValue("training.qualityTarget", fallback: trainer.qualityTarget)
            let metric = session.string("training.qualityMetric", fallback: trainer.qualityMetric)
            Text("Goal ≤ \(goal.formatted(.number.precision(.significantDigits(3)))) · \(metric == "mse" ? "MSE" : "Weighted loss")").font(.caption)
            if !session.isRemote {
                HStack(alignment: .top, spacing: 6) {
                    qualityForecastRow("Validation", forecast: trainer.qualityForecast)
                    Spacer(minLength: 0)
                    qualityForecastRow("Training", forecast: trainer.trainingQualityForecast)
                }.font(.caption2)
            }
        }
    }

    private func qualityForecastRow(_ title: String, forecast: QualityForecast) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.subheadline.weight(.semibold))
            switch forecast.outcome {
            case .reached:
                Label("Target reached", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
            case .insufficient:
                Text("Pending · 5 epochs needed")
                    .foregroundStyle(.secondary)
            case .stalled:
                Text("No finite ETA")
                    .foregroundStyle(.orange)
            case .uncertain:
                Text("No reliable finite forecast")
                    .foregroundStyle(.secondary)
            case .predicted(let remaining):
                Text("Estimated: \(remaining) more epochs").monospacedDigit()
                if let seconds = forecast.secondsRemaining {
                    Text("Time to target: \(etaText(seconds))").monospacedDigit()
                }
            }
        }
    }

    private var logCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Process output").font(.headline)
                Spacer()
                Button("Copy logs") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(dashboard.logs.joined(separator: "\n"), forType: .string)
                }
                .disabled(dashboard.logs.isEmpty)
            }
            ScrollView {
                Text(dashboard.logs.joined(separator: "\n"))
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .glassEffect(in: .rect(cornerRadius: 20))
    }

    private static func epochSignalSlug(_ name: String) -> String {
        let normalized = name.folding(options: [.diacriticInsensitive, .widthInsensitive], locale: Locale(identifier: "en_US_POSIX")).lowercased()
        let slug = normalized.replacingOccurrences(of: "[^a-z0-9]+", with: "-", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return String(slug.prefix(100))
    }

    private func applyActiveProject() {
        guard !trainer.running, let project = projects.project(id: selectedProjectID) else { return }
        trainer.epochSignalProject = Self.epochSignalSlug(project.name)
        trainer.dataset = project.destinationPath
        trainer.output = project.checkpointPath
    }

    private var previewGallery: some View {
        VStack(spacing: 12) {
            HStack {
                Text("Training and validation gallery")
                    .font(.title2).bold()
                Spacer()
                Button("Close") { showGallery = false }
            }
            Picker("Phase", selection: $galleryPhase) {
                Text("Training").tag("train")
                Text("Validation").tag("val")
            }
            .pickerStyle(.segmented)
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 440), spacing: 16)], spacing: 20) {
                    ForEach(trainer.galleryPreviews.filter { $0.split == galleryPhase }) { sample in
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Session \(sample.session) · Sample \(sample.sample)")
                                .font(.headline)
                            HStack(spacing: 8) {
                                Image(nsImage: sample.input).resizable().interpolation(.none)
                                    .aspectRatio(contentMode: .fit)
                                Image(nsImage: sample.predicted).resizable().interpolation(.none)
                                    .aspectRatio(contentMode: .fit)
                                Image(nsImage: sample.difference).resizable().interpolation(.none)
                                    .aspectRatio(contentMode: .fit)
                            }
                            .frame(height: 220)
                            Text("Input 224×224 · predicted 64×64 · RGB difference 64×64 (2×)")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                .padding()
            }
        }
        .padding()
        .frame(minWidth: 1050, minHeight: 700)
    }

    private func etaText(_ seconds: TimeInterval?) -> String {
        guard let seconds, seconds.isFinite, seconds >= 0 else { return "Calculating…" }
        let value = Int(seconds.rounded(.up))
        if value >= 3600 { return "\(value / 3600)h \((value % 3600) / 60)m" }
        if value >= 60 { return "\(value / 60)m \(value % 60)s" }
        return "\(value)s"
    }

    private func futurePreview(input: NSImage, predicted: NSImage, difference: NSImage) -> some View {
        GeometryReader { geometry in
            let tile = min((geometry.size.width - 24) / 5, geometry.size.height / 2)
            HStack(alignment: .center, spacing: 12) {
                Image(nsImage: input).resizable().interpolation(.high)
                    .frame(width: tile, height: tile)
                Image(nsImage: predicted).resizable().interpolation(.high)
                    .frame(width: tile * 2, height: tile * 2)
                Image(nsImage: difference).resizable().interpolation(.high)
                    .frame(width: tile * 2, height: tile * 2)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(height: 270)
    }

    private func chooseCheckpoint(_ update: (URL) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        if panel.runModal() == .OK, let url = panel.url { update(url) }
    }

    private func chooseFolder(_ update: (URL) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url { update(url) }
    }
#endif
    private func chooseInitializationCheckpoint() {
#if os(macOS)
        chooseCheckpoint { trainer.initializationCheckpoint = $0.path }
#endif
    }

}

#if os(macOS)
private struct KeyboardDistributionChart: View {
    let keys: [Int]
    let series: [String: [Double]]
    @State private var selectedKey: String?
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Share of frames with each key held. Multiple keys may be held simultaneously.").font(.caption).foregroundStyle(.secondary)
            ScrollView(.horizontal) {
                Chart {
                    ForEach(series.keys.sorted(), id: \.self) { name in
                        ForEach(keys.indices, id: \.self) { index in
                            if let values = series[name], index < values.count, values[index].isFinite {
                                BarMark(x: .value("Key", InputFrequencyReader.keyName(keys[index])),
                                        y: .value("Frames (%)", values[index]))
                                    .foregroundStyle(by: .value("Series", name.replacingOccurrences(of: "_", with: " ")))
                                    .position(by: .value("Series", name))
                                    .cornerRadius(3)
                            }
                        }
                    }
                }
                .chartYScale(domain: 0...100)
                .chartYAxisLabel("Frames with key held (%)")
                .chartLegend(position: .bottom, alignment: .leading)
                .chartXSelection(value: $selectedKey)
                .frame(minWidth: max(360, CGFloat(keys.count) * 70), minHeight: 240)
            }
            if let selectedKey, let index = keys.firstIndex(where: { InputFrequencyReader.keyName($0) == selectedKey }) {
                Text(selectedKey).font(.headline)
                ForEach(series.keys.sorted(), id: \.self) { name in
                    if let values = series[name], values.indices.contains(index), values[index].isFinite {
                        LabeledContent(name.replacingOccurrences(of: "_", with: " "), value: String(format: "%.2f%%", values[index]))
                    }
                }
            }
        }
    }
}

struct AugmentationPreviewGrid: View {
    @Environment(\.workspaceCellBounds) private var cellBounds
    let dataset: String
    let brightness: Double
    let contrast: Double
    let saturation: Double
    let sharpness: Double
    let hue: Double
    var flipProbability: Double = 0
    @State private var source: NSImage?
    @State private var previews: [NSImage] = []

    private var parameters: [Double] { [brightness, contrast, saturation, sharpness, hue] }

    private var tileSide: CGFloat {
        let bounds = cellBounds ?? CGSize(width: 576, height: 288)
        let padding = 2 * WorkspacePanelKind.settings.padding
        let availableWidth = (bounds.width - padding - 10) / 2
        let availableHeight = bounds.height - padding - 24 - 18 - 8
        return max(1, min((availableWidth - 12) / 2, (availableHeight - 4) / 2))
    }

    var body: some View {
        VStack(spacing: 3) {
            HStack {
                Text("−\(Int(hue * 360))°").frame(maxWidth: .infinity)
                Text("+\(Int(hue * 360))°").frame(maxWidth: .infinity)
            }.frame(width: tileSide * 2 + 4)
                .font(.caption2).foregroundStyle(.secondary)
            ForEach(0..<2, id: \.self) { row in
                HStack(spacing: 4) {
                    ForEach(0..<2, id: \.self) { column in
                        let index = row * 2 + column
                        Group {
                            if previews.indices.contains(index) {
                                Image(nsImage: previews[index]).resizable().scaledToFit()
                                    .scaleEffect(x: Double(index) + 0.5 <= flipProbability * 4 ? -1 : 1, y: 1)
                            } else {
                                ProgressView().controlSize(.small)
                            }
                        }
                        .frame(width: tileSide, height: tileSide)
                        .overlay(alignment: .bottomLeading) {
                            Text(row == 0 ? "Min" : "Max").font(.caption2)
                                .padding(3).background(.thinMaterial, in: .rect(cornerRadius: 4))
                        }
                    }
                }
            }
        }
        .task(id: dataset) {
            let path = dataset
            let selected = await Task.detached(priority: .utility) { () -> URL? in
                Self.randomFrame(in: path)
            }.value
            guard !Task.isCancelled else { return }
            source = selected.flatMap { NSImage(contentsOf: $0) } ?? NSApp.applicationIconImage
            refresh()
        }
        .onChange(of: parameters) { _, _ in refresh() }
    }

    nonisolated private static func randomFrame(in path: String) -> URL? {
        guard !path.isEmpty, let files = FileManager.default.enumerator(at: URL(fileURLWithPath: path), includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { return nil }
        var sessions: [URL: [URL]] = [:]
        while let url = files.nextObject() as? URL {
            let parent = url.deletingLastPathComponent()
            guard parent.lastPathComponent == "frames",
                  ["png", "jpg", "jpeg", "webp"].contains(url.pathExtension.lowercased()) else { continue }
            sessions[parent, default: []].append(url)
        }
        guard let session = sessions.values.randomElement() else { return nil }
        let ordered = session.sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
        let trim = ordered.count / 5
        return ordered[trim..<(ordered.count-trim)].randomElement()
    }

    private func refresh() {
        guard let source else { return }
        let side = 128
        guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: side, pixelsHigh: side,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: side * 4, bitsPerPixel: 32),
            let context = NSGraphicsContext(bitmapImageRep: bitmap) else { return }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = context
        let ratio = min(CGFloat(side) / max(1, source.size.width), CGFloat(side) / max(1, source.size.height))
        let width = source.size.width * ratio, height = source.size.height * ratio
        source.draw(in: CGRect(x: (CGFloat(side)-width)/2, y: (CGFloat(side)-height)/2, width: width, height: height))
        NSGraphicsContext.restoreGraphicsState()
        guard let bytes = bitmap.bitmapData else { return }
        let count = side * side
        let rgb = (0..<count).map { index -> SIMD3<Double> in
            let p = index * 4
            return SIMD3(Double(bytes[p])/255, Double(bytes[p+1])/255, Double(bytes[p+2])/255)
        }
        func luminance(_ pixel: SIMD3<Double>) -> Double {
            let red: Double = 0.2989 * pixel.x
            let green: Double = 0.587 * pixel.y
            let blue: Double = 0.114 * pixel.z
            return red + green + blue
        }
        var total: Double = 0
        for pixel in rgb { total += luminance(pixel) }
        let mean: Double = total / Double(count)
        func clamp(_ v: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(min(1,max(0,v.x)), min(1,max(0,v.y)), min(1,max(0,v.z)))
        }
        previews = (0..<4).compactMap { index in
            let sign = index < 2 ? -1.0 : 1.0
            let angle = (index % 2 == 0 ? -1.0 : 1.0) * hue * 2 * Double.pi
            let transformed = rgb.map { pixel -> SIMD3<Double> in
                let gray = luminance(pixel)
                let g = SIMD3<Double>(repeating: gray)
                let m = SIMD3<Double>(repeating: mean)
                let saturationFactor: Double = 1 + sign * saturation
                let contrastFactor: Double = 1 + sign * contrast
                let brightnessFactor: Double = 1 + sign * brightness
                let saturated: SIMD3<Double> = g + (pixel - g) * saturationFactor
                let contrasted: SIMD3<Double> = m + (saturated - m) * contrastFactor
                let v: SIMD3<Double> = contrasted * brightnessFactor
                let r: Double = v.x
                let green: Double = v.y
                let blue: Double = v.z
                let y: Double = 0.299 * r + 0.587 * green + 0.114 * blue
                let i: Double = 0.596 * r - 0.274 * green - 0.322 * blue
                let q: Double = 0.211 * r - 0.523 * green + 0.312 * blue
                let ir = i*cos(angle)-q*sin(angle), qr = i*sin(angle)+q*cos(angle)
                let redOut: Double = y + 0.956 * ir + 0.621 * qr
                let greenOut: Double = y - 0.272 * ir - 0.647 * qr
                let blueOut: Double = y - 1.106 * ir + 1.703 * qr
                return clamp(SIMD3<Double>(redOut, greenOut, blueOut))
            }
            guard let output = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: side, pixelsHigh: side,
                bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                bytesPerRow: side*4, bitsPerPixel: 32), let dest = output.bitmapData else { return nil }
            for p in 0..<count {
                var value = transformed[p]
                if index >= 2 && sharpness > 0 {
                    var sum = SIMD3<Double>(repeating: 0)
                    for dy in -1...1 { for dx in -1...1 {
                        let x = min(side-1,max(0,p%side+dx)), y = min(side-1,max(0,p/side+dy))
                        sum += transformed[y*side+x]
                    } }
                    value = clamp(value + sharpness*(value-sum/9))
                }
                dest[p*4] = UInt8(value.x*255)
                dest[p*4+1] = UInt8(value.y*255)
                dest[p*4+2] = UInt8(value.z*255)
                dest[p*4+3] = bytes[p*4+3]
            }
            let image = NSImage(size: NSSize(width: side, height: side))
            image.addRepresentation(output)
            return image
        }
    }
}


struct DirectionalKeyPresets: View {
    @Binding var left: String
    @Binding var right: String

    private func preset(_ title: String, leftCode: String, rightCode: String) -> some View {
        let selected = left == leftCode && right == rightCode
        return Button {
            left = leftCode
            right = rightCode
        } label: {
            Label(title, systemImage: selected ? "checkmark.circle.fill" : "circle")
        }
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                preset("Arrow keys", leftCode: "123", rightCode: "124")
                preset("WASD", leftCode: "0", rightCode: "2")
                preset("IJKL", leftCode: "38", rightCode: "37")
            }.buttonStyle(.glass)
            if ![("123", "124"), ("0", "2"), ("38", "37")].contains(where: { $0.0 == left && $0.1 == right }) {
                Text("Custom mapping — choose a preset to replace it.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

struct TrainingSpeedometerPanel: View {
    let dataset: String
    @State private var showSetup = false
    var body: some View {
        WorkspaceAction(title: "Speedometer OCR", icon: "speedometer", infoTopic: "ocr") {
            showSetup = true
        }
        .disabled(dataset.isEmpty)
        .sheet(isPresented: $showSetup) {
            SpeedometerView(dataset: URL(fileURLWithPath: dataset))
        }
    }
}

#endif

@MainActor final class MobileTrainingSettings: ObservableObject {
    // iOS state is a presentation fallback for the canonical TrainingView.
    // It is not a local Python execution backend.
    @Published var selectedAdvancedKeys: Set<Int>? = nil
    @Published var python = ""
    @Published var flipProbability = UserDefaults.standard.object(forKey: "GameAINet.flip.probability") as? Double ?? 0
    @Published var flipLeft = UserDefaults.standard.string(forKey: "GameAINet.flip.left") ?? "123"
    @Published var flipRight = UserDefaults.standard.string(forKey: "GameAINet.flip.right") ?? "124"
    @Published var qualityMetric = UserDefaults.standard.string(forKey: "GameAINet.training.qualityMetric") ?? "mse"
    @Published var qualityTarget = UserDefaults.standard.object(forKey: "GameAINet.training.qualityTarget") as? Double ?? 0.02
    @Published var stateClip = UserDefaults.standard.object(forKey: "GameAINet.training.stateClip") as? Double ?? 1.0
    @Published var totalCacheGiB = UserDefaults.standard.object(forKey: "GameAINet.training.totalCacheGiB") as? Double ?? 0
    @Published var validationCacheGiB = UserDefaults.standard.object(forKey: "GameAINet.training.validationCacheGiB") as? Double ?? 0
    @Published var prefetchWorkers = UserDefaults.standard.object(forKey: "GameAINet.training.prefetchWorkers") as? Int ?? 1
    @Published var prefetchSteps = UserDefaults.standard.object(forKey: "GameAINet.training.prefetchSteps") as? Int ?? 1
    @Published var profileSteps = UserDefaults.standard.object(forKey: "GameAINet.training.profileSteps") as? Int ?? 0
    @Published var sequenceLength = UserDefaults.standard.object(forKey: "GameAINet.training.sequenceLength") as? Int ?? 4
    @Published var mouseLossScale = UserDefaults.standard.object(forKey: "GameAINet.training.mouseLossScale") as? Double ?? 500.0 { didSet { UserDefaults.standard.set(mouseLossScale, forKey: "GameAINet.training.mouseLossScale") } }
    @Published var actionLossScale = UserDefaults.standard.object(forKey: "GameAINet.training.actionLossScale") as? Double ?? 100.0 { didSet { UserDefaults.standard.set(actionLossScale, forKey: "GameAINet.training.actionLossScale") } }
    @Published var lossMode = UserDefaults.standard.string(forKey: "GameAINet.training.lossMode") ?? "mse" { didSet { UserDefaults.standard.set(lossMode, forKey: "GameAINet.training.lossMode") } }
    @Published var learningRate = UserDefaults.standard.object(forKey: "GameAINet.training.learningRate") as? Double ?? 0.0001 { didSet { UserDefaults.standard.set(learningRate, forKey: "GameAINet.training.learningRate") } }
    @Published var colorAugmentation = UserDefaults.standard.bool(forKey: "GameAINet.training.colorAugmentation") { didSet { UserDefaults.standard.set(colorAugmentation, forKey: "GameAINet.training.colorAugmentation") } }
    @Published var brightnessAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.brightnessAugmentation") as? Double ?? 0.2 { didSet { UserDefaults.standard.set(brightnessAugmentation, forKey: "GameAINet.training.brightnessAugmentation") } }
    @Published var contrastAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.contrastAugmentation") as? Double ?? 0.2 { didSet { UserDefaults.standard.set(contrastAugmentation, forKey: "GameAINet.training.contrastAugmentation") } }
    @Published var saturationAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.saturationAugmentation") as? Double ?? 0.2 { didSet { UserDefaults.standard.set(saturationAugmentation, forKey: "GameAINet.training.saturationAugmentation") } }
    @Published var sharpnessAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.sharpnessAugmentation") as? Double ?? 0.25 { didSet { UserDefaults.standard.set(sharpnessAugmentation, forKey: "GameAINet.training.sharpnessAugmentation") } }
    @Published var hueAugmentation = UserDefaults.standard.object(forKey: "GameAINet.training.hueAugmentation") as? Double ?? 0.02 { didSet { UserDefaults.standard.set(hueAugmentation, forKey: "GameAINet.training.hueAugmentation") } }
    @Published var currentFrameDropout = UserDefaults.standard.object(forKey: "GameAINet.training.currentFrameDropout") as? Double ?? 0.005 { didSet { UserDefaults.standard.set(currentFrameDropout, forKey: "GameAINet.training.currentFrameDropout") } }
    @Published var controlHistoryDropout = UserDefaults.standard.object(forKey: "GameAINet.training.controlHistoryDropout") as? Double ?? 0.005 { didSet { UserDefaults.standard.set(controlHistoryDropout, forKey: "GameAINet.training.controlHistoryDropout") } }
    @Published var epochs = UserDefaults.standard.object(forKey: "GameAINet.training.epochs") as? Int ?? 20 { didSet { UserDefaults.standard.set(epochs, forKey: "GameAINet.training.epochs") } }
    @Published var batchSize = UserDefaults.standard.object(forKey: "GameAINet.training.batchSize") as? Int ?? 2 { didSet { UserDefaults.standard.set(batchSize, forKey: "GameAINet.training.batchSize") } }
    @Published var videoStreams = UserDefaults.standard.object(forKey: "GameAINet.training.videoStreams") as? Int ?? 2 { didSet { UserDefaults.standard.set(videoStreams, forKey: "GameAINet.training.videoStreams") } }
    @Published var tbpttFrames = UserDefaults.standard.object(forKey: "GameAINet.training.tbpttFrames") as? Int ?? 4 { didSet { UserDefaults.standard.set(tbpttFrames, forKey: "GameAINet.training.tbpttFrames") } }
    @Published var backbone = UserDefaults.standard.string(forKey: "GameAINet.training.backbone") ?? "mobilenet" { didSet { UserDefaults.standard.set(backbone, forKey: "GameAINet.training.backbone") } }
    @Published var predictFutureFrames = UserDefaults.standard.bool(forKey: "GameAINet.training.predictFutureFrames") { didSet { UserDefaults.standard.set(predictFutureFrames, forKey: "GameAINet.training.predictFutureFrames") } }
    @Published var futureDiversityWeight = UserDefaults.standard.object(forKey: "GameAINet.training.futureDiversityWeight") as? Double ?? 0.5 { didSet { UserDefaults.standard.set(futureDiversityWeight, forKey: "GameAINet.training.futureDiversityWeight") } }
    @Published var futureDiversityThreshold = UserDefaults.standard.object(forKey: "GameAINet.training.futureDiversityThreshold") as? Double ?? 0.2 { didSet { UserDefaults.standard.set(futureDiversityThreshold, forKey: "GameAINet.training.futureDiversityThreshold") } }
    @Published var futureDiversityPixels = UserDefaults.standard.object(forKey: "GameAINet.training.futureDiversityPixels") as? Int ?? 128 { didSet { UserDefaults.standard.set(futureDiversityPixels, forKey: "GameAINet.training.futureDiversityPixels") } }
    @Published var mouseMode = UserDefaults.standard.string(forKey: "GameAINet.training.mouseMode") ?? "auto" { didSet { UserDefaults.standard.set(mouseMode, forKey: "GameAINet.training.mouseMode") } }
    @Published var fusionWidth = UserDefaults.standard.object(forKey: "GameAINet.training.fusionWidth") as? Int ?? 4096 { didSet { UserDefaults.standard.set(fusionWidth, forKey: "GameAINet.training.fusionWidth") } }
    @Published var actionWidth = UserDefaults.standard.object(forKey: "GameAINet.training.actionWidth") as? Int ?? 1024 { didSet { UserDefaults.standard.set(actionWidth, forKey: "GameAINet.training.actionWidth") } }
    @Published var summaryWidth = UserDefaults.standard.object(forKey: "GameAINet.training.summaryWidth") as? Int ?? 1024 { didSet { UserDefaults.standard.set(summaryWidth, forKey: "GameAINet.training.summaryWidth") } }
    @Published var resumeTraining = UserDefaults.standard.bool(forKey: "GameAINet.training.resumeTraining") { didSet { UserDefaults.standard.set(resumeTraining, forKey: "GameAINet.training.resumeTraining") } }
    @Published var initializationMode = UserDefaults.standard.string(forKey: "GameAINet.training.initializationMode") ?? (UserDefaults.standard.object(forKey: "GameAINet.training.usePretrainedWeights") as? Bool ?? true ? "imagenet" : "random") { didSet { UserDefaults.standard.set(initializationMode, forKey: "GameAINet.training.initializationMode") } }
    @Published var initializationCheckpoint = UserDefaults.standard.string(forKey: "GameAINet.training.initializationCheckpoint") ?? "" { didSet { UserDefaults.standard.set(initializationCheckpoint, forKey: "GameAINet.training.initializationCheckpoint") } }
}
@MainActor final class MobileClassifierSettings: ObservableObject {
    @Published var selectedSimpleKeys: Set<Int>? = nil
    @Published var keys = UserDefaults.standard.string(forKey: "GameAINet.mlp.keys") ?? "126,125,123,124,49"
    @Published var flipProbability = UserDefaults.standard.object(forKey: "GameAINet.flip.probability") as? Double ?? 0
    @Published var flipLeft = UserDefaults.standard.string(forKey: "GameAINet.flip.left") ?? "123"
    @Published var flipRight = UserDefaults.standard.string(forKey: "GameAINet.flip.right") ?? "124"
    @Published var simpleBackbone = UserDefaults.standard.string(forKey: "GameAINet.simple.backbone") ?? "mobilenet" {
        didSet { UserDefaults.standard.set(simpleBackbone, forKey: "GameAINet.simple.backbone") }
    }
    @Published var simplePretrained = UserDefaults.standard.object(forKey: "GameAINet.simple.pretrained") as? Bool ?? true {
        didSet { UserDefaults.standard.set(simplePretrained, forKey: "GameAINet.simple.pretrained") }
    }
    @Published var simpleFreeze = UserDefaults.standard.object(forKey: "GameAINet.simple.freeze") as? Bool ?? false {
        didSet { UserDefaults.standard.set(simpleFreeze, forKey: "GameAINet.simple.freeze") }
    }
    @Published var simpleBatch = UserDefaults.standard.object(forKey: "GameAINet.simple.batch") as? Int ?? 32 {
        didSet { UserDefaults.standard.set(simpleBatch, forKey: "GameAINet.simple.batch") }
    }
    @Published var simpleLR = UserDefaults.standard.object(forKey: "GameAINet.simple.lr") as? Double ?? 0.001 {
        didSet { UserDefaults.standard.set(simpleLR, forKey: "GameAINet.simple.lr") }
    }
    @Published var simpleBalance = UserDefaults.standard.object(forKey: "GameAINet.simple.balance") as? Bool ?? true {
        didSet { UserDefaults.standard.set(simpleBalance, forKey: "GameAINet.simple.balance") }
    }
    @Published var simpleBalanceTop = UserDefaults.standard.object(forKey: "GameAINet.simple.balanceTop") as? Int ?? 4 {
        didSet { UserDefaults.standard.set(simpleBalanceTop, forKey: "GameAINet.simple.balanceTop") }
    }
    @Published var detector = UserDefaults.standard.string(forKey: "GameAINet.mlp.detector.v2") ?? "yolo26roadft" {
        didSet { UserDefaults.standard.set(detector, forKey: "GameAINet.mlp.detector.v2") }
    }
    @Published var customWeights = UserDefaults.standard.string(forKey: "GameAINet.mlp.weights") ?? "" {
        didSet { UserDefaults.standard.set(customWeights, forKey: "GameAINet.mlp.weights") }
    }
    @Published var confidence = UserDefaults.standard.object(forKey: "GameAINet.mlp.confidence") as? Double ?? 0.25 {
        didSet { UserDefaults.standard.set(confidence, forKey: "GameAINet.mlp.confidence") }
    }
    @Published var detectionWorkers = UserDefaults.standard.object(forKey: "GameAINet.mlp.workers") as? Int ?? 20 {
        didSet { UserDefaults.standard.set(detectionWorkers, forKey: "GameAINet.mlp.workers") }
    }
    @Published var detectionBatch = UserDefaults.standard.object(forKey: "GameAINet.mlp.detectBatch") as? Int ?? 64 {
        didSet { UserDefaults.standard.set(detectionBatch, forKey: "GameAINet.mlp.detectBatch") }
    }
    @Published var hidden = UserDefaults.standard.string(forKey: "GameAINet.mlp.hidden") ?? "256,128" {
        didSet { UserDefaults.standard.set(hidden, forKey: "GameAINet.mlp.hidden") }
    }
    @Published var dropout = UserDefaults.standard.object(forKey: "GameAINet.mlp.dropout") as? Double ?? 0.1 {
        didSet { UserDefaults.standard.set(dropout, forKey: "GameAINet.mlp.dropout") }
    }
    @Published var batch = UserDefaults.standard.object(forKey: "GameAINet.mlp.batch") as? Int ?? 128 {
        didSet { UserDefaults.standard.set(batch, forKey: "GameAINet.mlp.batch") }
    }
    @Published var learningRate = UserDefaults.standard.object(forKey: "GameAINet.mlp.lr") as? Double ?? 0.001 {
        didSet { UserDefaults.standard.set(learningRate, forKey: "GameAINet.mlp.lr") }
    }
    @Published var simpleEpochs = UserDefaults.standard.object(forKey: "GameAINet.simple.epochs") as? Int ?? 20 {
        didSet { UserDefaults.standard.set(simpleEpochs, forKey: "GameAINet.simple.epochs") }
    }
    @Published var epochs = UserDefaults.standard.object(forKey: "GameAINet.mlp.epochs") as? Int ?? 20 {
        didSet { UserDefaults.standard.set(epochs, forKey: "GameAINet.mlp.epochs") }
    }
}
// LEGACY REFERENCE — remove only after validating that the canonical TrainingView
// presents the same settings, plots, controls and resizing behavior on both platforms.
// Excluded from every build target; kept temporarily for parity review.
#if false
struct MobileTrainingView: View {
    var session: ProjectSessionBindings = .local
    @ObservedObject var classifier: MobileClassifierSettings
    @ObservedObject var projects: ProjectStore
    @ObservedObject var trainer: MobileTrainingSettings
    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
    @State private var learningRateText = ""
    @State private var unusedPython = ""
    private var activeMode: String { session.string("training.mode", fallback: modelMode) }
    private var active: Bool { session.bool("training.running", fallback: false) || session.bool("training.classifier.running", fallback: false) }
    private var isMacHost: Bool { session.isRemote && session.hostPlatform == .mac }
    @State private var showSummary = false
    var onPlay: () -> Void = {}
    private var preprocessing: Bool { active && session.string("training.classifier.phase", fallback: "") == "preprocess" }
    var body: some View {
        Group {
        if isMacHost && preprocessing {
            SharedPreprocessingDashboard(data: remoteDashboardMetrics(session: session, activeMode: activeMode), completed: session.integerValue("training.classifier.preprocessCompleted", fallback: 0), total: session.integerValue("training.classifier.preprocessTotal", fallback: 0), fps: session.doubleValue("training.classifier.preprocessFPS", fallback: 0), eta: session.optionalNumber("training.classifier.preprocessETA"), elapsed: session.optionalNumber("training.classifier.preprocessElapsed"), stop: { session.action("training.stop") {} }, gallery: { EmptyView() })
        } else if isMacHost && (active || showSummary) {
            SharedTrainingDashboard(dashboard: remoteDashboardMetrics(session: session, activeMode: activeMode), isTraining: active, canPlay: !remoteDashboardMetrics(session: session, activeMode: activeMode).points.isEmpty, stop: { session.action("training.stop") {} }, back: { showSummary = false }, play: onPlay, preview: { WorkspacePanel(title: "Future-frame preview", icon: "photo") { Text("Image transfer deferred") } }, quality: { WorkspacePanel(title: "Target quality", icon: "target") { Text(session.string("training.qualityMetric", fallback: "")); Text(session.doubleValue("training.qualityTarget", fallback: 0).formatted()) } }, extras: { EmptyView() })
        } else {
        GeometryReader { viewport in
            WorkspaceSurface {
                WorkspaceHeading(title: "Training studio", subtitle: "Configure models", icon: "brain.head.profile", status: session.isRemote ? session.string("training.status", fallback: "") : "Training execution unavailable on iOS", running: session.bool("training.running", fallback: false) || session.bool("training.classifier.running", fallback: false))
                WorkspaceMosaic(viewport: viewport.size) {
                    WorkspacePanel(title: "Training approach", icon: "brain.head.profile") {
                        Picker("Training approach", selection: session.trainingMode($modelMode)) {
                            Text("Advanced Vision").tag("vision")
                            Text("Simple Vision").tag("simple")
                            Text("YOLO + MLP").tag("mlp")
                        }
                    }.workspaceCell(.small)
                    WorkspaceAction(title: "Start training", icon: "play.fill") { session.action("training.start") {} }
                        .disabled(!session.isRemote || active || session.bool("host.busy", fallback: true)).workspaceCell(.tiny)
                    if isMacHost && activeMode != "vision" {
                        WorkspaceAction(title: "Preprocess dataset", icon: "gearshape") { session.action("training.prepare") {} }
                            .disabled(active || session.bool("host.busy", fallback: true)).workspaceCell(.tiny)
                    }
                    WorkspacePanel(title: "Dataset and checkpoints", icon: "folder", compact: true) {
                        LabeledContent("Dataset", value: session.string("training.dataset", fallback: projects.project(id: projects.selectedProjectID)?.destinationPath ?? "No project"))
                        LabeledContent("Checkpoints", value: session.string("training.output", fallback: projects.project(id: projects.selectedProjectID)?.checkpointPath ?? ""))
                    }.workspaceCell(.small)
                    SharedTrainingAugmentationPanel(colorAugmentation: session.toggle($trainer.colorAugmentation, field: "training.colorAugmentation"), brightnessAugmentation: session.number($trainer.brightnessAugmentation, field: "training.brightnessAugmentation"), contrastAugmentation: session.number($trainer.contrastAugmentation, field: "training.contrastAugmentation"), saturationAugmentation: session.number($trainer.saturationAugmentation, field: "training.saturationAugmentation"), sharpnessAugmentation: session.number($trainer.sharpnessAugmentation, field: "training.sharpnessAugmentation"), hueAugmentation: session.number($trainer.hueAugmentation, field: "training.hueAugmentation"), dataset: session.isRemote ? "" : (projects.project(id: projects.selectedProjectID)?.destinationPath ?? ""), flipProbability: isMacHost ? session.number(.constant(0.0), field: "training.flipProbability") : nil, flipLeft: isMacHost ? session.text(.constant(""), field: "training.flipLeft") : nil, flipRight: isMacHost ? session.text(.constant(""), field: "training.flipRight") : nil)
                    if activeMode == "vision" {
                    if isMacHost {
                WorkspacePanel(title: "Target model quality", icon: "brain.head.profile", infoTopic: "quality", compact: true) {
                    WorkspaceLabeledPicker("Metric", selection: session.text(.constant("mse"), field: "training.qualityMetric")) {
                        Text("Unweighted MSE").tag("mse")
                        Text("Weighted loss").tag("weighted")
                    }
                    HStack {
                        Text("Good enough when loss ≤")
                        TextField("Target loss", value: session.number(.constant(0.0), field: "training.qualityTarget"), format: .number)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 110)
                    }
                }.workspaceCell(.small)
                WorkspacePanel(title: "Recurrent state", icon: "slider.horizontal.3", infoTopic: "gru", compact: true) {
                    HStack {
                        Text("Recurrent input clip (±)")
                        TextField("1.0", value: session.number(.constant(1.0), field: "training.stateClip"), format: .number)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 100)
                    }
                    }.workspaceCell(.small)
                SharedCachePrefetchPanel(total: session.number(.constant(0.0), field: "training.totalCacheGiB"), validation: session.number(.constant(0.0), field: "training.validationCacheGiB"), workers: session.integer(.constant(1), field: "training.prefetchWorkers"), steps: session.integer(.constant(1), field: "training.prefetchSteps"), maximum: session.doubleValue("host.maximumCacheGiB", fallback: 0))
                WorkspacePanel(title: "Profiling and gradients", icon: "slider.horizontal.3", infoTopic: "gradient-accumulation", compact: true) {
                    Stepper("Profiling steps: \(session.integerValue("training.profileSteps", fallback: 0))", value: session.integer(.constant(1), field: "training.profileSteps"), in: 0...64)
                    Stepper("Gradient accumulation frames: \(session.integerValue("training.sequenceLength", fallback: 2))", value: session.integer(.constant(1), field: "training.sequenceLength"), in: 2...32)
                    }.workspaceCell(.small)

                    }
                    SharedTrainingBatchPanels(resumeTraining: session.toggle($trainer.resumeTraining, field: "training.resume"), epochs: session.integer($trainer.epochs, field: "training.epochs"), batchSize: session.integer($trainer.batchSize, field: "training.batchSize"), videoStreams: session.integer($trainer.videoStreams, field: "training.videoStreams"), tbpttFrames: session.integer($trainer.tbpttFrames, field: "training.tbpttFrames"))
                    SharedTrainingOptimizerPanel(learningRate: session.number($trainer.learningRate, field: "training.learningRate"), learningRateText: $learningRateText, python: $unusedPython)
                        SharedTrainingLossPanel(lossMode: session.text($trainer.lossMode, field: "training.lossMode"), actionLossScale: session.number($trainer.actionLossScale, field: "training.actionLossScale"), mouseLossScale: session.number($trainer.mouseLossScale, field: "training.mouseLossScale"))
                        SharedTrainingDropoutPanel(currentFrameDropout: session.number($trainer.currentFrameDropout, field: "training.currentFrameDropout"), controlHistoryDropout: session.number($trainer.controlHistoryDropout, field: "training.controlHistoryDropout"))
                        SharedTrainingArchitecturePanel(backbone: session.text($trainer.backbone, field: "training.backbone"), initializationMode: session.text($trainer.initializationMode, field: "training.initializationMode"), resumeTraining: session.toggle($trainer.resumeTraining, field: "training.resume"), initializationCheckpoint: session.text($trainer.initializationCheckpoint, field: "training.initializationCheckpoint"), fusionWidth: session.integer($trainer.fusionWidth, field: "training.fusionWidth"), actionWidth: session.integer($trainer.actionWidth, field: "training.actionWidth"), summaryWidth: session.integer($trainer.summaryWidth, field: "training.summaryWidth"), predictFutureFrames: session.toggle($trainer.predictFutureFrames, field: "training.predictFutureFrames"), futureDiversityWeight: session.number($trainer.futureDiversityWeight, field: "training.futureDiversityWeight"), futureDiversityThreshold: session.number($trainer.futureDiversityThreshold, field: "training.futureDiversityThreshold"), futureDiversityPixels: session.integer($trainer.futureDiversityPixels, field: "training.futureDiversityPixels"), mouseMode: session.text($trainer.mouseMode, field: "training.mouseMode"), canChooseCheckpoint: false, chooseCheckpoint: {})
                    } else {
                        if activeMode != "simple" {
                        WorkspacePanel(title: "Training duration", icon: "clock", infoTopic: "epochs") {
                            Picker("Epochs", selection: session.integer($classifier.epochs, field: "training.mlp.epochs")) {
                                ForEach([5,10,20,50,100,150,200,250,300,500,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000], id: \.self) { Text($0.formatted()).tag($0) }
                            }
                        }.workspaceCell(.small)
                        }
                        if activeMode == "simple" {
                            SharedSimpleClassifierPanel(simpleBackbone: session.text($classifier.simpleBackbone, field: "training.simple.backbone"), simplePretrained: session.toggle($classifier.simplePretrained, field: "training.simple.simplePretrained"), simpleFreeze: session.toggle($classifier.simpleFreeze, field: "training.simple.simpleFreeze"), simpleBatch: session.integer($classifier.simpleBatch, field: "training.simple.batch"), simpleLR: session.number($classifier.simpleLR, field: "training.simple.learningRate"), epochs: session.integer($classifier.simpleEpochs, field: "training.simple.epochs"), resumeTraining: trainer.resumeTraining, running: false)
                            SharedSimpleBalancePanel(simpleBalance: session.toggle($classifier.simpleBalance, field: "training.simple.balance"), simpleBalanceTop: session.integer($classifier.simpleBalanceTop, field: "training.simple.simpleBalanceTop"), running: false)
                        } else {
                            SharedDetectorPanel(detector: session.text($classifier.detector, field: "training.mlp.detector"), customWeights: $classifier.customWeights, confidence: session.number($classifier.confidence, field: "training.mlp.confidence"), detectionWorkers: session.integer($classifier.detectionWorkers, field: "training.mlp.detectionWorkers"), detectionBatch: session.integer($classifier.detectionBatch, field: "training.mlp.detectionBatch"), running: false)
                            SharedDenseMLPPanel(hidden: session.text($classifier.hidden, field: "training.mlp.hidden"), dropout: session.number($classifier.dropout, field: "training.mlp.dropout"), batch: session.integer($classifier.batch, field: "training.mlp.batch"), learningRate: session.number($classifier.learningRate, field: "training.mlp.learningRate"), running: false)
                        }
                    }
                }
            }
        }
        }
        }
        .onChange(of: active) { wasActive, nowActive in
            if wasActive && !nowActive { showSummary = !remoteDashboardMetrics(session: session, activeMode: activeMode).points.isEmpty }
        }
        .onChange(of: activeMode) { _, _ in showSummary = false }
    }
}
#endif // Legacy MobileTrainingView is a noncompiled reference only.

struct SharedRemoteKeySelectionPanel: View {
    let session: ProjectSessionBindings
    let field: String
    let choicesField: String
    @Binding var selection: Set<Int>?
    var body: some View {
        let entries = session.objects(choicesField)
        let keys = entries.compactMap { item -> (Int, String, Int)? in
            guard case .integer(let code)? = item["code"],
                  case .text(let name)? = item["name"],
                  case .integer(let count)? = item["count"] else { return nil }
            return (code, name, count)
        }
        SharedKeyboardSelectionGrid(
            counts: Dictionary(keys.map { ($0.0, $0.2) }, uniquingKeysWith: { _, last in last }),
            names: Dictionary(keys.map { ($0.0, $0.1) }, uniquingKeysWith: { _, last in last }),
            loading: session.value(choicesField) == nil,
            selection: $selection)
            .disabled(session.value(field) == nil)
            .opacity(session.value(field) == nil ? 0.4 : 1)

    }
}

struct SharedTrainingArchitecturePanel: View {
    @Binding var backbone: String
    @Binding var initializationMode: String
    @Binding var resumeTraining: Bool
    @Binding var initializationCheckpoint: String
    @Binding var fusionWidth: Int
    @Binding var actionWidth: Int
    @Binding var summaryWidth: Int
    @Binding var predictFutureFrames: Bool
    @Binding var futureDiversityWeight: Double
    @Binding var futureDiversityThreshold: Double
    @Binding var futureDiversityPixels: Int
    @Binding var mouseMode: String
    let canChooseCheckpoint: Bool
    let chooseCheckpoint: () -> Void
    var body: some View {
                WorkspacePanel(title: "Model architecture and initial weights", icon: "brain.head.profile", infoTopic: "encoder", settingsColumns: true) {
                    WorkspaceLabeledPicker("Image encoder", selection: $backbone) {
                        Text("MobileNetV3 Small").tag("mobilenet")
                        Text("MobileNetV3 Large").tag("mobilenet_large")
                        Text("ResNet18").tag("resnet18")
                        Text("ResNet34").tag("resnet34")
                        Text("ResNet50").tag("resnet50")
                        Text("ResNet101").tag("resnet101")
                        Text("EfficientNet-B0").tag("efficientnet")
                        Text("EfficientNet-B2").tag("efficientnet_b2")
                        Text("EfficientNet-B3").tag("efficientnet_b3")
                        Text("EfficientNet-B4").tag("efficientnet_b4")
                    }
                    WorkspaceLabeledPicker("Initialize weights", selection: $initializationMode) {
                        Text("Random — all weights").tag("random")
                        Text("ImageNet — visual encoder only").tag("imagenet")
                        Text("Previous model — shared core, new controls").tag("core")
                        Text("Previous model — all weights").tag("full")
                    }
                    .disabled(resumeTraining)
                    if !resumeTraining && (initializationMode == "core" || initializationMode == "full") {
                        HStack {
                            if canChooseCheckpoint {
                                Text(initializationCheckpoint.isEmpty ? "No source checkpoint selected" : initializationCheckpoint)
                                    .lineLimit(1).truncationMode(.middle)
                                Spacer()
                                Button("Choose checkpoint…") { chooseCheckpoint() }
                            } else {
                                TextField("Checkpoint path on host", text: $initializationCheckpoint)
                                    .textFieldStyle(.roundedBorder)
                            }
                        }
                        Text(initializationMode == "core"
                             ? "Loads the visual encoder and shared network. Keyboard and mouse mappings are rebuilt from this project's recordings, and control layers start randomly initialized."
                             : "Loads all model weights. The key vocabulary, mouse mode and visual encoder must match the source checkpoint.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else if !resumeTraining {
                        Text(initializationMode == "imagenet"
                             ? "Downloads pretrained encoder weights when needed; the remaining layers start randomly initialized."
                             : "Starts all model weights from random initialization.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        HStack { Text("Dense network widths").font(.headline); EducationInfoButton(topic: "fusion") }
                        WorkspaceLabeledPicker("Fusion layers", selection: $fusionWidth) {
                            ForEach([1024,2048,3072,4096], id: \.self) { Text("\($0) units").tag($0) }
                        }
                        WorkspaceLabeledPicker("Action GRU", selection: $actionWidth) {
                            ForEach([256,512,768,1024], id: \.self) { Text("\($0) units").tag($0) }
                        }
                        WorkspaceLabeledPicker("Long-context summary", selection: $summaryWidth) {
                            ForEach([256,512,768,1024], id: \.self) { Text("\($0) units").tag($0) }
                        }
                    }
                    .disabled(resumeTraining)
                    Toggle("Predict four future RGB frames (64×64 grid)", isOn: $predictFutureFrames)
                    if predictFutureFrames {
                        WorkspaceLabeledPicker("Future diversity loss weight", selection: $futureDiversityWeight) {
                            Text("Off").tag(0.0)
                            ForEach([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0], id: \.self) {
                                Text(String($0)).tag($0)
                            }
                        }
                        Group {
                            WorkspaceLabeledPicker("Future diversity MAE threshold", selection: $futureDiversityThreshold) {
                                ForEach([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5], id: \.self) {
                                    Text(String($0)).tag($0)
                                }
                            }
                            WorkspaceLabeledPicker("Sampled pixels per image", selection: $futureDiversityPixels) {
                                ForEach([16, 32, 64, 128, 256, 512, 1024], id: \.self) {
                                    Text(String($0)).tag($0)
                                }
                            }
                        }
                        .disabled(futureDiversityWeight == 0)
                    }
                    WorkspaceLabeledPicker("Mouse signal", selection: $mouseMode) {
                        Text("Automatic detection").tag("auto")
                        Text("Cursor displacement").tag("cursor")
                        Text("Raw mouse delta").tag("raw")
                    }
                }.workspaceCell(.medium)
    }
}

struct SharedTrainingDropoutPanel: View {
    @Binding var currentFrameDropout: Double
    @Binding var controlHistoryDropout: Double
    var body: some View {
                WorkspacePanel(title: "Structured input dropout", icon: "slider.horizontal.3", infoTopic: "dropout", compact: true) {
                    WorkspaceLabeledPicker("Current frame", selection: $currentFrameDropout) {
                        Text("Off").tag(0.0)
                        Text("0.1%").tag(0.001)
                        Text("0.5% (default)").tag(0.005)
                        Text("1%").tag(0.01)
                    }
                    WorkspaceLabeledPicker("Keyboard + mouse history", selection: $controlHistoryDropout) {
                        Text("Off").tag(0.0)
                        Text("0.1%").tag(0.001)
                        Text("0.5% (default)").tag(0.005)
                        Text("1%").tag(0.01)
                    }
                }.workspaceCell(.small)
    }
}

private struct SharedTrainingBatchPanels: View {
    @Binding var resumeTraining: Bool
    @Binding var epochs: Int
    @Binding var batchSize: Int
    @Binding var videoStreams: Int
    @Binding var tbpttFrames: Int
    var body: some View {
                WorkspacePanel(title: "Epochs and batches", icon: "slider.horizontal.3", infoTopic: "batch-size", settingsColumns: true) {
                    WorkspaceLabeledPicker(resumeTraining ? "Additional epochs" : "Epochs", selection: $epochs) {
                        ForEach([5, 10, 20, 50, 100, 150, 200, 250, 300, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000], id: \.self) { n in Text(n.formatted()).tag(n) }
                    }
                    .pickerStyle(.menu)
                    WorkspaceLabeledPicker("Batch size", selection: $batchSize) {
                        ForEach([1,2,4,8,16,32,64,128], id: \.self) { Text(String($0)).tag($0) }
                    }
                    Stepper("Video-only streams per batch: \(videoStreams)", value: $videoStreams, in: 0...max(0, batchSize - 1))
                    }.workspaceCell(.small)
                WorkspacePanel(title: "Recurrent backpropagation", icon: "slider.horizontal.3", infoTopic: "tbptt", compact: true) {
                    WorkspaceLabeledPicker("Recurrent backpropagation", selection: $tbpttFrames) {
                        Text("Detached (1 frame)").tag(1)
                        Text("2 frames").tag(2)
                        Text("3 frames").tag(3)
                        Text("4 frames").tag(4)
                        Text("8 frames").tag(8)
                        Text("16 frames").tag(16)
                    }
                    }.workspaceCell(.small)
    }
}

struct SharedTrainingAugmentationPanel: View {
    @Binding var colorAugmentation: Bool
    @Binding var brightnessAugmentation: Double
    @Binding var contrastAugmentation: Double
    @Binding var saturationAugmentation: Double
    @Binding var sharpnessAugmentation: Double
    @Binding var hueAugmentation: Double
    let dataset: String
    var flipProbability: Binding<Double>? = nil
    var flipLeft: Binding<String>? = nil
    var flipRight: Binding<String>? = nil
    var body: some View {
                Group {
                    if colorAugmentation {
                        WorkspacePanel(title: "Image augmentation", icon: "slider.horizontal.3", infoTopic: "augmentation", compact: true) {
                        HStack(alignment: .top, spacing: 10) {
                            VStack(alignment: .leading, spacing: 4) {
                                Toggle("Enable image augmentation", isOn: $colorAugmentation)
                        HStack {
                            Text("Brightness ±\(Int(brightnessAugmentation * 100))%")
                            Slider(value: $brightnessAugmentation, in: 0...0.5, step: 0.05)
                        }
                        HStack {
                            Text("Contrast ±\(Int(contrastAugmentation * 100))%")
                            Slider(value: $contrastAugmentation, in: 0...0.5, step: 0.05)
                        }
                        HStack {
                            Text("Saturation ±\(Int(saturationAugmentation * 100))%")
                            Slider(value: $saturationAugmentation, in: 0...0.5, step: 0.05)
                        }
                        HStack {
                            Text("Sharpness +0–\(Int(sharpnessAugmentation * 100))%")
                            Slider(value: $sharpnessAugmentation, in: 0...0.5, step: 0.05)
                        }
                        HStack {
                            Text("Hue ±\(Int(hueAugmentation * 360))°")
                            Slider(value: $hueAugmentation, in: 0...0.05, step: 0.005)
                        }

                                if let probability = flipProbability {
                                    Divider()
                                    Text("Horizontal flip").font(.headline)
                                    Slider(value: probability, in: 0...1, step: 0.05) {
                                        Text("Probability: \(probability.wrappedValue, format: .percent)")
                                    }
#if os(macOS)
                                    if let left = flipLeft, let right = flipRight {
                                        DirectionalKeyPresets(left: left, right: right)
                                    }
#endif
                                }
                            }.frame(maxWidth: .infinity, alignment: .leading)
#if os(macOS)
                            AugmentationPreviewGrid(dataset: dataset, brightness: brightnessAugmentation, contrast: contrastAugmentation, saturation: saturationAugmentation, sharpness: sharpnessAugmentation, hue: hueAugmentation, flipProbability: flipProbability?.wrappedValue ?? 0)
                                .frame(maxWidth: .infinity, maxHeight: .infinity)
#endif
                        }
                        }
                    } else {
                        WorkspaceAction(title: "Image augmentation", icon: "photo.badge.plus") {
                            colorAugmentation = true
                        }.help("Enable image augmentation")
                    }
                }.workspaceCell(colorAugmentation ? .large : .tiny)
    }
}

struct SharedTrainingLossPanel: View {
    @Binding var lossMode: String
    @Binding var actionLossScale: Double
    @Binding var mouseLossScale: Double
    var body: some View {
                WorkspacePanel(title: "Loss function", icon: "slider.horizontal.3", infoTopic: "loss", compact: true) {
                    WorkspaceLabeledPicker("Objective", selection: $lossMode) {
                        Text("Frequency-weighted MSE (one-hot)").tag("mse")
                        Text("Frequency-weighted MAE (one-hot)").tag("mae")
                        Text("Composite (CE / BCE / Huber)").tag("composite")
                    }
                    WorkspaceLabeledPicker("Keyboard weight", selection: $actionLossScale) {
                        Text("1×").tag(1.0)
                        Text("10×").tag(10.0)
                        Text("25×").tag(25.0)
                        Text("100× (default)").tag(100.0)
                        Text("200×").tag(200.0)
                    }
                    WorkspaceLabeledPicker("Mouse weight", selection: $mouseLossScale) {
                        Text("1×").tag(1.0)
                        Text("10×").tag(10.0)
                        Text("100×").tag(100.0)
                        Text("250×").tag(250.0)
                        Text("500× (default)").tag(500.0)
                        Text("1000×").tag(1000.0)
                    }
                    }.workspaceCell(.small)
    }
}
private struct SharedTrainingOptimizerPanel: View {
    @Binding var learningRate: Double
    @Binding var learningRateText: String
    @Binding var python: String
    var showsPython: Bool = true
    var body: some View {
        WorkspacePanel(title: "Optimizer", icon: "slider.horizontal.3", compact: true) {
                    HStack {
                        EducationLabel(title: "Learning rate", topic: "learning-rate")
                        TextField("Learning rate", text: $learningRateText)
                            .onChange(of: learningRateText) { _, text in
                                if let value = Double(text.replacingOccurrences(of: ",", with: ".")), value.isFinite && value > 0 { learningRate = value }
                            }
                            .textFieldStyle(.roundedBorder)
                    }
#if os(macOS)
            if showsPython {
                HStack {
                    Text("Python executable")
                    TextField("python3", text: $python).textFieldStyle(.roundedBorder)
                }
            }
#endif
        }.workspaceCell(.small)
        .onAppear { learningRateText = String(learningRate) }
        .onChange(of: learningRate) { _, rate in learningRateText = String(rate) }
    }
}

struct SharedCachePrefetchPanel: View {
    @Binding var total: Double
    @Binding var validation: Double
    @Binding var workers: Int
    @Binding var steps: Int
    let maximum: Double
    private var training: Double { max(0, total - validation) }
    private var trainingLimit: Double { maximum.isFinite ? max(0, maximum - validation) : 0 }
    private var validationLimit: Double { maximum.isFinite ? max(0, maximum - training) : 0 }

    // A stepped SwiftUI Slider requires at least one full positive step.
    // A host without a cache budget (or an exhausted budget) has no adjustable range.
    @ViewBuilder
    private func cacheSlider(title: String, value: Binding<Double>, limit: Double) -> some View {
        if limit >= 1 {
            Slider(value: Binding(get: { min(limit, max(0, value.wrappedValue)) },
                                  set: { value.wrappedValue = $0 }),
                   in: 0...limit, step: 1) {
                Text(title)
            }
        } else {
            LabeledContent(title) {
                Text("Unavailable").foregroundStyle(.secondary)
            }
        }
    }

    var body: some View {
        WorkspacePanel(title: "Image cache and prefetch", icon: "slider.horizontal.3", infoTopic: "prefetch", compact: true) {
            cacheSlider(title: "Training: \(Int(training)) GiB",
                        value: Binding(get: { training }, set: { total = $0 + validation }),
                        limit: trainingLimit)
            cacheSlider(title: "Validation: \(Int(validation)) GiB",
                        value: Binding(get: { validation }, set: { let oldTraining = training; validation = $0; total = oldTraining + $0 }),
                        limit: validationLimit)
            HStack(spacing: 4) {
                Text("Prefetch").font(.caption)
                Stepper("Workers: \(workers)", value: $workers, in: 1...32)
                Stepper("Steps: \(steps)", value: $steps, in: 0...32)
            }.controlSize(.small)
        }.workspaceCell(.small)
    }
}

#if os(iOS)
import UIKit
#endif
private struct DashboardEpoch: Identifiable {
    var id: Int { epoch }
    let epoch: Int
    let train: Double
    let validation: Double
    var accuracy: Double? = nil
    var keyboard: Double? = nil
    var mouse: Double? = nil
    var trainKeyboard: Double? = nil
    var trainMouse: Double? = nil
    var trainMSE: Double? = nil
    var validationMSE: Double? = nil
}

private struct DashboardMetrics {
    let status: String
    let epoch: Int
    let epochs: Int
    let phase: String
    let phaseProgress: Double
    let overallProgress: Double
    let epochETA: Double?
    let totalETA: Double?
    let points: [DashboardEpoch]
    let keys: [Int]
    let distributions: [String: [Double]]
    let logs: [String]
    let detectionPreviews: [String]
    let classification: Bool
}

private struct EpochMetricChart: View {
    let points: [DashboardEpoch]
    let training: (DashboardEpoch) -> Double?
    let validation: (DashboardEpoch) -> Double?
    let unit: String
    var percentage = false
    @State private var selectedEpoch: Int?
    @State private var logarithmic = false
    private struct Sample: Identifiable {
        let epoch: Int
        let value: Double
        let series: String
        let segment: Int
        var id: String { "\(series)-\(epoch)" }
    }
    private var samples: [Sample] {
        var result: [Sample] = []
        for (name, getter) in [("Training", training), ("Validation", validation)] {
            var segment = 0
            var previous: Int?
            for point in points.sorted(by: { $0.epoch < $1.epoch }) {
                guard let value = getter(point), value.isFinite else { segment += 1; previous = nil; continue }
                if let previous, point.epoch != previous + 1 { segment += 1 }
                result.append(Sample(epoch: point.epoch, value: value, series: name, segment: segment))
                previous = point.epoch
            }
        }
        return result
    }
    private func number(_ value: Double) -> String { String(format: "%.6g", value) }
    var body: some View {
        let data = samples
        let canLog = !percentage && !data.isEmpty && data.allSatisfy { $0.value > 0 }
        let useLog = logarithmic && canLog
        let epoch = selectedEpoch.flatMap { target in data.min(by: { abs($0.epoch - target) < abs($1.epoch - target) })?.epoch } ?? data.map(\.epoch).max()
        let current = data.filter { $0.epoch == epoch }
        let best = data.filter { $0.series == "Validation" }.min { percentage ? $0.value > $1.value : $0.value < $1.value }
        let values = data.map { useLog ? log10($0.value) : $0.value }
        let low = values.min() ?? 0
        let high = values.max() ?? 1
        let margin = max((high - low) * 0.08, abs(high) * 0.02, 0.000001)
        let domain = percentage ? 0.0...100.0 : (low - margin)...(high + margin)
        VStack(alignment: .leading, spacing: 10) {
            if data.isEmpty {
                ContentUnavailableView("No measurements yet", systemImage: "chart.xyaxis.line")
            } else {
                HStack {
                    Text("Epoch \(epoch ?? 0)").font(.caption.weight(.semibold))
                    ForEach(current) { sample in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(sample.series).font(.caption2).foregroundStyle(.secondary)
                            Text(number(sample.value)).font(.system(.title3, design: .rounded).monospacedDigit())
                                .foregroundStyle(sample.series == "Training" ? Color.blue : Color.orange)
                        }
                    }
                    Spacer()
                    if canLog { Toggle("Log", isOn: $logarithmic).toggleStyle(.switch).controlSize(.small) }
                }
                Chart {
                    ForEach(data) { sample in
                        LineMark(x: .value("Epoch", sample.epoch), y: .value(unit, useLog ? log10(sample.value) : sample.value), series: .value("Segment", "\(sample.series)-\(sample.segment)"))
                            .foregroundStyle(by: .value("Series", sample.series))
                            .lineStyle(StrokeStyle(lineWidth: 2.2, dash: sample.series == "Validation" ? [5, 3] : []))
                            .interpolationMethod(.linear)
                        if data.count <= 80 || sample.epoch == epoch {
                            PointMark(x: .value("Epoch", sample.epoch), y: .value(unit, useLog ? log10(sample.value) : sample.value))
                                .foregroundStyle(by: .value("Series", sample.series))
                                .symbolSize(sample.epoch == epoch ? 55 : 16)
                        }
                    }
                    if let epoch { RuleMark(x: .value("Selected epoch", epoch)).foregroundStyle(.secondary.opacity(0.5)) }
                }
                .chartForegroundStyleScale(["Training": Color.blue, "Validation": Color.orange])
                .chartLegend(position: .bottom, alignment: .leading)
                .chartYScale(domain: domain)
                .chartXAxisLabel("Epoch")
                .chartYAxisLabel(useLog ? "\(unit) · logarithmic" : unit)
                .chartXAxis { AxisMarks(values: .automatic(desiredCount: 6)) { AxisGridLine(); AxisTick(); AxisValueLabel() } }
                .chartYAxis {
                    AxisMarks(values: .automatic(desiredCount: 5)) { value in
                        AxisGridLine(); AxisTick()
                        AxisValueLabel {
                            if let v = value.as(Double.self) { Text(number(useLog ? pow(10, v) : v)) }
                        }
                    }
                }
                .chartXSelection(value: $selectedEpoch)
                .id(useLog)
                .frame(minHeight: 180)
                if let best { Text("Best validation: \(number(best.value)) · epoch \(best.epoch)").font(.caption).foregroundStyle(.secondary) }
            }
        }
    }
}


private func remoteDashboardMetrics(session: ProjectSessionBindings, activeMode: String) -> DashboardMetrics {
            let classifier = activeMode != "vision"
            let prefix = classifier ? "training.classifier." : "training."
            let historyKey = classifier ? "training.classifier.history" : "training.advanced.history"
            func scalar(_ value: RemoteProtocol.Value?) -> Double? {
                if case .number(let n)? = value, n.isFinite { return n }
                return nil
            }
            func number(_ entry: [String: RemoteProtocol.Value], _ key: String) -> Double? { scalar(entry[key]) }
            let history = session.objects(historyKey).compactMap { row -> DashboardEpoch? in
                guard case .integer(let epoch)? = row["epoch"],
                      let train = number(row, "train"), let validation = number(row, "validation") else { return nil }
                return DashboardEpoch(epoch: epoch, train: train, validation: validation,
                    accuracy: number(row, "accuracy"), keyboard: number(row, "keyboard"), mouse: number(row, "mouse"),
                    trainKeyboard: number(row, "trainKeyboard"), trainMouse: number(row, "trainMouse"),
                    trainMSE: number(row, "trainMSE"), validationMSE: number(row, "validationMSE"))
            }
            var distributions: [String: [Double]] = [:]
            if case .object(let values)? = session.value(prefix + "distributions") {
                for (name, value) in values {
                    if case .array(let samples) = value {
                        distributions[name] = samples.compactMap { scalar($0) }
                    }
                }
            }
            let logs: [String] = {
                guard case .array(let entries)? = session.value(classifier ? "training.classifier.logs" : "training.advanced.logs") else { return [] }
                return entries.compactMap { if case .text(let s) = $0 { return s }; return nil }
            }()
            return DashboardMetrics(
                status: session.string(prefix + "status", fallback: ""),
                epoch: session.integerValue(prefix + "currentEpoch", fallback: 0),
                epochs: session.integerValue(prefix + "targetEpoch", fallback: 0),
                phase: session.string(prefix + "phase", fallback: ""),
                phaseProgress: session.doubleValue(prefix + "phaseProgress", fallback: 0),
                overallProgress: session.doubleValue(prefix + "overallProgress", fallback: 0),
                epochETA: session.optionalNumber(prefix + "epochETA"), totalETA: session.optionalNumber(prefix + "totalETA"),
                points: history, keys: session.integers(prefix + "distributionKeys", fallback: []),
                distributions: distributions, logs: logs, detectionPreviews: [], classification: classifier)
}

private struct SharedTrainingDashboard<Preview: View, Quality: View, Extras: View>: View {
    let dashboard: DashboardMetrics
    let isTraining: Bool
    let canPlay: Bool
    let stop: () -> Void
    let back: () -> Void
    let play: () -> Void
    @ViewBuilder let preview: () -> Preview
    @ViewBuilder let quality: () -> Quality
    @ViewBuilder let extras: () -> Extras
    var body: some View {
        let data = dashboard
        return GeometryReader { area in
            WorkspaceSurface {
                WorkspaceHeading(title: "Training studio", subtitle: "Configure and train gameplay models", icon: "brain.head.profile", status: data.status, running: isTraining)
                GlassEffectContainer(spacing: 12) {
                WorkspaceMosaic(viewport: area.size) {
                    if isTraining { Group {
                        progressCard("Current epoch", progress: data.phaseProgress,
                            subtitle: "Epoch \(data.epoch)/\(data.epochs) · \(data.phase) · ETA \(etaText(data.epochETA))").workspaceCell(.wide)
                        progressCard("Overall progress", progress: data.overallProgress,
                            subtitle: "ETA \(etaText(data.totalETA))").workspaceCell(.wide)
                    } }
                    WorkspacePanel(title: "Training control", icon: "slider.horizontal.3", compact: true) {
                        Text(isTraining ? "Training in progress" : "Training summary").font(.caption)
                        Text(data.status).lineLimit(1).foregroundStyle(.secondary)
                        if isTraining {
                            Button("Stop training") { stop() }
                                .buttonStyle(.glassProminent).controlSize(.large).tint(.red)
                        } else {
                            Button("Back to training settings") { back() }
                            Button("Test model in Play") { play() }
                                .buttonStyle(.glassProminent).controlSize(.large)
                                .disabled(!canPlay)
                        }
                    }.workspaceCell(.small)
                    if !isTraining {
                        chartCard("Run summary") {
                            HStack {
                                metricValue("Completed epoch", data.points.last.map { Double($0.epoch) })
                                metricValue("Best validation loss", data.points.map(\.validation).min())
                                metricValue("Final training loss", data.points.last?.train)
                                metricValue("Final validation loss", data.points.last?.validation)
                            }
                        }.workspaceCell(.medium)
                    }
                    Group {
                        trainingLossCard.workspaceCell(.large)
                        if data.classification { classifierAccuracyCard.workspaceCell(.large) }
                        if !data.classification {
                            actionLossCard.workspaceCell(.large)
                            mouseLossCard.workspaceCell(.large)
                            mseCard.workspaceCell(.large)
                            preview().workspaceCell(.large)
                        }
                    }
                    extras()
                    if !data.distributions.isEmpty {
                        chartCard("Keyboard held-state distribution · recorded vs predicted") {
                            SharedDashboardDistribution(keys: data.keys, series: data.distributions)
                        }.workspaceCell(.large)
                    }
                    latestMetricsCard.workspaceCell(.small)
                    if !data.classification { quality().workspaceCell(.small) }
                    logCard.workspaceCell(.large)
                }
                }
            }
        }
    }


    private func progressCard(_ title: String, progress: Double, subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.headline)
                Text(subtitle).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                Spacer()
                Text("\(Int(progress * 100))%").monospacedDigit()
            }
            ProgressView(value: max(0, min(1, progress.isFinite ? progress : 0)))
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        .glassEffect(in: .rect(cornerRadius: 16))
    }

    private func chartCard<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.title3.weight(.semibold))
            content().frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(18)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .glassEffect(in: .rect(cornerRadius: 24))
    }

    private var latestMetricsCard: some View {
        WorkspacePanel(title: "Latest completed epoch · exact metrics", icon: "chart.bar", compact: true) {
            if let p = dashboard.points.last {
                LazyVGrid(columns: Array(repeating: GridItem(.flexible()), count: 3), alignment: .leading, spacing: 2) {
                    metricValue("Training loss", p.train)
                    metricValue("Validation loss", p.validation)
                    if let accuracy = p.accuracy { metricValue("Validation key accuracy (%)", accuracy * 100) }
                    if let value = p.trainMSE { metricValue("Train MSE", value) }
                    if let value = p.validationMSE { metricValue("Validation MSE", value) }
                    if let value = p.trainKeyboard { metricValue("Keyboard · train", value) }
                    if let value = p.keyboard { metricValue("Keyboard · validation", value) }
                    if let value = p.trainMouse { metricValue("Mouse · train", value) }
                    if let value = p.mouse { metricValue("Mouse · validation", value) }
                }
            } else { Text("Exact losses available after the first completed epoch").foregroundStyle(.secondary) }
        }
    }

    private func metricValue(_ name: String, _ value: Double?) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(name).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
            Text(value.map { String(format: "%.6g", $0) } ?? "—")
                .font(.system(.callout, design: .monospaced).weight(.semibold))
                .lineLimit(1).minimumScaleFactor(0.7)
                .textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var trainingLossCard: some View {
        chartCard(dashboard.classification ? "Classification loss" : "Weighted objective") {
            EpochMetricChart(points: dashboard.points, training: { $0.train }, validation: { $0.validation }, unit: "Loss")
        }
    }
    private var classifierAccuracyCard: some View {
        chartCard("Keyboard accuracy · validation") {
            EpochMetricChart(points: dashboard.points, training: { _ in nil }, validation: { $0.accuracy.map { $0 * 100 } }, unit: "Accuracy (%)", percentage: true)
        }
    }
    private var actionLossCard: some View {
        chartCard("Keyboard loss") {
            EpochMetricChart(points: dashboard.points, training: { $0.trainKeyboard }, validation: { $0.keyboard }, unit: "Loss")
        }
    }
    private var mouseLossCard: some View {
        chartCard("Mouse loss") {
            EpochMetricChart(points: dashboard.points, training: { $0.trainMouse }, validation: { $0.mouse }, unit: "Loss")
        }
    }
    private var mseCard: some View {
        chartCard("Unweighted MSE · diagnostic") {
            EpochMetricChart(points: dashboard.points, training: { $0.trainMSE }, validation: { $0.validationMSE }, unit: "MSE")
        }
    }


    private func etaText(_ seconds: TimeInterval?) -> String {
        guard let seconds, seconds.isFinite, seconds >= 0 else { return "Calculating…" }
        let value = Int(seconds.rounded(.up))
        if value >= 3600 { return "\(value / 3600)h \((value % 3600) / 60)m" }
        if value >= 60 { return "\(value / 60)m \(value % 60)s" }
        return "\(value)s"
    }


    private var logCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Process output").font(.headline)
                Spacer()
                Button("Copy logs") {
#if os(macOS)
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(dashboard.logs.joined(separator: "\n"), forType: .string)
#else
                    UIPasteboard.general.string = dashboard.logs.joined(separator: "\n")
#endif
                }
                .disabled(dashboard.logs.isEmpty)
            }
            ScrollView {
                Text(dashboard.logs.joined(separator: "\n"))
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .glassEffect(in: .rect(cornerRadius: 20))
    }


}

struct SharedDashboardDistribution: View {
    let keys: [Int]
    let series: [String: [Double]]

    private struct Sample: Identifiable {
        let series: String
        let key: Int
        let value: Double
        var id: String { "\(series):\(key)" }
    }

    private var samples: [Sample] {
        series.keys.sorted().flatMap { name -> [Sample] in
            let values = series[name] ?? []
            return keys.indices.compactMap { index -> Sample? in
                guard index < values.count, values[index].isFinite else { return nil }
                return Sample(series: name, key: keys[index], value: values[index])
            }
        }
    }

    var body: some View {
        Chart(samples) { point in
            BarMark(x: .value("Key", String(point.key)),
                    y: .value("Frequency", point.value))
                .foregroundStyle(by: .value("Series", point.series))
                .position(by: .value("Series", point.series))
        }
    }
}

private struct SharedPreprocessingDashboard<Gallery: View>: View {
    let data: DashboardMetrics
    let completed: Int
    let total: Int
    let fps: Double
    let eta: Double?
    let elapsed: Double?
    let stop: () -> Void
    @ViewBuilder let gallery: () -> Gallery
    var body: some View {
        GeometryReader { area in
            WorkspaceSurface {
                WorkspaceHeading(title: "Preprocessing dataset", subtitle: data.status, icon: "photo.on.rectangle.angled")
                GlassEffectContainer(spacing: 12) {
                    WorkspaceMosaic(viewport: area.size) {
                        progressCard("Preprocessing progress", progress: data.phaseProgress,
                            subtitle: "\(completed) / \(total) frames · ETA \(etaText(eta))").workspaceCell(.wide)
                        WorkspacePanel(title: "Preprocessing", icon: "clock", compact: true) {
                            Text("\(fps, specifier: "%.1f") FPS · Elapsed \(etaText(elapsed))").font(.caption)
                            Button("Stop preprocessing") { stop() }.buttonStyle(.glass).tint(.red)
                        }.workspaceCell(.small)
                        gallery()
                        logCard.workspaceCell(.large)
                    }
                }
            }
        }
    }


    private func progressCard(_ title: String, progress: Double, subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.headline)
                Text(subtitle).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                Spacer()
                Text("\(Int(progress * 100))%").monospacedDigit()
            }
            ProgressView(value: max(0, min(1, progress.isFinite ? progress : 0)))
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        .glassEffect(in: .rect(cornerRadius: 16))
    }


    private func etaText(_ seconds: TimeInterval?) -> String {
        guard let seconds, seconds.isFinite, seconds >= 0 else { return "Calculating…" }
        let value = Int(seconds.rounded(.up))
        if value >= 3600 { return "\(value / 3600)h \((value % 3600) / 60)m" }
        if value >= 60 { return "\(value / 60)m \(value % 60)s" }
        return "\(value)s"
    }



    private var logCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Process output").font(.headline)
                Spacer()
                Button("Copy logs") {
#if os(macOS)
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(data.logs.joined(separator: "\n"), forType: .string)
#else
                    UIPasteboard.general.string = data.logs.joined(separator: "\n")
#endif
                }
                .disabled(data.logs.isEmpty)
            }
            ScrollView {
                Text(data.logs.joined(separator: "\n"))
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .glassEffect(in: .rect(cornerRadius: 20))
    }


}
