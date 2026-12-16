import SwiftUI
import Charts
import AppKit

struct TrainingView: View {
    @ObservedObject var trainer: TrainingController
    @ObservedObject var projects: ProjectStore
    @ObservedObject var mlp: MLPTrainingController
    @AppStorage("GameAINet.training.mode") private var modelMode = "vision"
    private var selectedProjectID: String { projects.selectedProjectID }
    @State private var learningRateText = ""
    @State private var stateClipText = ""
    @State private var showGallery = false
    @State private var showEpochSignal = false
    @State private var galleryPhase = "train"
    @Binding var selectedTab: Int
    @State private var summaryMode: String? = nil
    @State private var selectedDetectionPreview: String?
    @State private var previewExportError: String?
    private var isTraining: Bool { trainer.running || mlp.running }
    private var summaryCheckpoint: String {
        let folder = URL(fileURLWithPath: trainer.output)
        let mode = summaryMode ?? modelMode
        return folder.appendingPathComponent(mode == "vision" ? "advanced" : mode).appendingPathComponent("best.pt").path
    }

    var body: some View {
        VStack(spacing: 0) {
            if !isTraining && summaryMode == nil {
                HStack {
                    Button("EpochSignal · remote training monitor", systemImage: "antenna.radiowaves.left.and.right") { showEpochSignal = true }.buttonStyle(.glass)
                    Spacer()
                }.padding(12)
            }
            Group {
                if mlp.running && mlp.phase == "preprocess" {
                    preprocessingDashboard
                } else if isTraining || summaryMode != nil {
                    trainingDashboard
                } else if modelMode == "simple" {
                    MLPTrainingView(controller: mlp, trainer: trainer, simple: true)
                } else if modelMode == "mlp" {
                    MLPTrainingView(controller: mlp, trainer: trainer)
                } else if trainer.running {
                    trainingDashboard
                } else {
                    configurationForm
                }
            }
        }
        .onChange(of: trainer.running) { _, running in
            if running { summaryMode = "vision" }
        }
        .onChange(of: mlp.running) { _, running in
            if running { summaryMode = modelMode }
            else if mlp.currentEpoch == 0 { summaryMode = nil }
        }
        .onChange(of: modelMode) {  if !isTraining { summaryMode = nil } }
        .onChange(of: selectedProjectID) {  if !isTraining { summaryMode = nil } }
        .sheet(isPresented: $showEpochSignal) {
            VStack(alignment: .leading, spacing: 16) {
                HStack { Text("EpochSignal · remote training monitor").font(.title2.bold()); Spacer(); Button("Done") { showEpochSignal = false }.buttonStyle(.glassProminent).controlSize(.large) }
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
            learningRateText = String(trainer.learningRate)
            stateClipText = String(trainer.stateClip)
            applyActiveProject()
            trainer.restoreMetrics()
        }
        .onChange(of: trainer.output) { _, path in
            trainer.restoreMetrics()

        }
        .onChange(of: selectedProjectID) { _, id in
            applyActiveProject()
        }
    }

    private var configurationForm: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                GlassEffectContainer(spacing: 12) {
                    WorkspaceMosaic(viewport: viewport.size) {
                        WorkspaceSharedControls()
            WorkspacePanel(title: "Overview", icon: "slider.horizontal.3") {
                Label("Advanced Vision", systemImage: "brain.head.profile").font(.title2.bold()).foregroundStyle(Color.blue)
                Text("Visual encoder · recurrent control prediction · future-frame learning").font(.callout).foregroundStyle(.secondary)
            }.workspaceCell(.medium)
            if trainer.running {
                WorkspacePanel(title: "Training status", icon: "slider.horizontal.3") {
                    HStack {
                        Text(trainer.status)
                        Spacer()
                        Button("Stop training") { trainer.stop() }
                    }
                    ProgressView(value: trainer.phaseProgress)
                    HStack {
                        Text("Epoch \(trainer.currentEpoch)/\(trainer.targetEpoch) · \(trainer.phase == "train" ? "Training" : "Validation") · \(Int(trainer.phaseProgress * 100))%")
                        Spacer()
                        Text("ETA: \(etaText(trainer.epochETA))")
                    }
                    .font(.caption).monospacedDigit()
                    ProgressView(value: trainer.overallProgress)
                    HStack {
                        Text("Total training · \(Int(trainer.overallProgress * 100))%")
                        Spacer()
                        Text("ETA: \(etaText(trainer.totalETA))")
                    }
                    .font(.caption).monospacedDigit()
                }.workspaceCell(.medium)
            } else {
                WorkspacePanel(title: "Start new training or resume", icon: "slider.horizontal.3") {
                    TrainingRunModePicker(resume: $trainer.resumeTraining, output: trainer.output, folder: "advanced")
                    Text(trainer.resumeTraining ? "Continue with the saved model and optimizer. Epochs are additional." : "Start a new run using the initialization settings below. Existing checkpoints may be overwritten.").font(.caption).foregroundStyle(.secondary)
                }.workspaceCell(.medium)
                WorkspacePanel(title: "Dataset and checkpoints", icon: "slider.horizontal.3") {
                    HStack {
                        Text(trainer.dataset.isEmpty ? "No dataset selected" : trainer.dataset)
                            .lineLimit(1).truncationMode(.middle)
                        Spacer()

                    }
                    HStack {
                        Text(trainer.output.isEmpty ? "No checkpoint directory" : trainer.output)
                            .lineLimit(1).truncationMode(.middle)
                        Spacer()

                    }
                }.workspaceCell(.small)
                if !trainer.dataset.isEmpty {
                    WorkspacePanel(title: "Select keyboard keys to include", icon: "keyboard") {
                        Text("Exclude accidental key presses. Excluded keys are ignored in training and validation without modifying recordings.").font(.caption).foregroundStyle(.secondary)
                        if trainer.resumeTraining || trainer.initializationMode == "full" {
                            Text("The existing checkpoint fixes the keyboard vocabulary. Start a new run with random, ImageNet or shared-core initialization to change it.").font(.caption).foregroundStyle(.secondary)
                        }
                        KeyboardSelectionView(directory: trainer.dataset, selection: $trainer.selectedAdvancedKeys, selectionDataset: $trainer.advancedSelectionDataset)
                            .disabled(trainer.resumeTraining || trainer.initializationMode == "full")
                    }.workspaceCell(.large)
                    WorkspacePanel(title: "Dataset input distribution", icon: "chart.xyaxis.line") {
                        InputFrequencyChart(directory: URL(fileURLWithPath: trainer.dataset), selectedKeys: modelMode == "simple" ? mlp.selectedSimpleKeys : (modelMode == "mlp" ? Set(mlp.keys.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }) : nil))
                    }.workspaceCell(.large)
                }
                WorkspacePanel(title: "Model architecture and initial weights", icon: "brain.head.profile") {
                    HStack { EducationInfoButton(topic: "encoder"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    Picker("Image encoder", selection: $trainer.backbone) {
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
                    Picker("Initialize weights", selection: $trainer.initializationMode) {
                        Text("Random — all weights").tag("random")
                        Text("ImageNet — visual encoder only").tag("imagenet")
                        Text("Previous model — shared core, new controls").tag("core")
                        Text("Previous model — all weights").tag("full")
                    }
                    .disabled(trainer.resumeTraining)
                    if !trainer.resumeTraining && (trainer.initializationMode == "core" || trainer.initializationMode == "full") {
                        HStack {
                            Text(trainer.initializationCheckpoint.isEmpty ? "No source checkpoint selected" : trainer.initializationCheckpoint)
                                .lineLimit(1).truncationMode(.middle)
                            Spacer()
                            Button("Choose checkpoint…") { chooseCheckpoint { trainer.initializationCheckpoint = $0.path } }
                        }
                        Text(trainer.initializationMode == "core"
                             ? "Loads the visual encoder and shared network. Keyboard and mouse mappings are rebuilt from this project's recordings, and control layers start randomly initialized."
                             : "Loads all model weights. The key vocabulary, mouse mode and visual encoder must match the source checkpoint.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else if !trainer.resumeTraining {
                        Text(trainer.initializationMode == "imagenet"
                             ? "Downloads pretrained encoder weights when needed; the remaining layers start randomly initialized."
                             : "Starts all model weights from random initialization.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Text("Larger encoders can extract richer visual features but increase training time and memory use. Changing encoder architecture requires starting a new model rather than resuming an incompatible checkpoint.")
                        .font(.caption).foregroundStyle(.secondary)
                    VStack(alignment: .leading, spacing: 8) {
                        HStack { Text("Dense network widths").font(.headline); EducationInfoButton(topic: "fusion") }
                        Picker("Fusion layers", selection: $trainer.fusionWidth) {
                            ForEach([1024,2048,3072,4096], id: \.self) { Text("\($0) units").tag($0) }
                        }
                        Picker("Action GRU", selection: $trainer.actionWidth) {
                            ForEach([256,512,768,1024], id: \.self) { Text("\($0) units").tag($0) }
                        }
                        Picker("Long-context summary", selection: $trainer.summaryWidth) {
                            ForEach([256,512,768,1024], id: \.self) { Text("\($0) units").tag($0) }
                        }
                        Text("Defaults preserve the existing architecture. Smaller widths reduce parameters and may improve speed. New widths require a fresh training run; resume restores checkpoint widths.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    .disabled(trainer.resumeTraining)
                    Toggle("Predict four future RGB frames (64×64 grid)", isOn: $trainer.predictFutureFrames)
                    Text("Predicts screenshots +3, +6, +9 and +12, each 32×32. Adds a 4096-unit dense layer, RGB projection and two 3×3 convolutions.")
                        .font(.caption).foregroundStyle(.secondary)
                    if trainer.predictFutureFrames {
                        Picker("Future diversity loss weight", selection: $trainer.futureDiversityWeight) {
                            Text("Off").tag(0.0)
                            ForEach([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0], id: \.self) {
                                Text(String($0)).tag($0)
                            }
                        }
                        Group {
                            Picker("Future diversity MAE threshold", selection: $trainer.futureDiversityThreshold) {
                                ForEach([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5], id: \.self) {
                                    Text(String($0)).tag($0)
                                }
                            }
                            Picker("Sampled pixels per image", selection: $trainer.futureDiversityPixels) {
                                ForEach([16, 32, 64, 128, 256, 512, 1024], id: \.self) {
                                    Text(String($0)).tag($0)
                                }
                            }
                        }
                        .disabled(trainer.futureDiversityWeight == 0)
                        Text("Penalizes low average MAE between randomly paired predictions. Samples new RGB pixel positions each batch. Defaults: weight 0.5, threshold 0.2, 128 pixels. Validation loss is unchanged.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Picker("Mouse signal", selection: $trainer.mouseMode) {
                        Text("Automatic detection").tag("auto")
                        Text("Cursor displacement").tag("cursor")
                        Text("Raw mouse delta").tag("raw")
                    }
                    Text("Six multi-scale frames · shared image encoder · 8192 recurrent features · 30 keyboard/button events + 30 mouse movements")
                        .font(.caption).foregroundStyle(.secondary)
                }.workspaceCell(.large)
                WorkspacePanel(title: "Structured input dropout", icon: "slider.horizontal.3") {
                    HStack { EducationInfoButton(topic: "dropout"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    Picker("Current frame", selection: $trainer.currentFrameDropout) {
                        Text("Off").tag(0.0)
                        Text("0.1%").tag(0.001)
                        Text("0.5% (default)").tag(0.005)
                        Text("1%").tag(0.01)
                    }
                    Picker("Keyboard + mouse history", selection: $trainer.controlHistoryDropout) {
                        Text("Off").tag(0.0)
                        Text("0.1%").tag(0.001)
                        Text("0.5% (default)").tag(0.005)
                        Text("1%").tag(0.01)
                    }
                    Text("Training only. Keyboard and mouse history are masked together; previous predictions remain available. Current-frame dropout masks its encoded features without altering the image cache.")
                        .font(.caption).foregroundStyle(.secondary)
                }.workspaceCell(.medium)
                WorkspacePanel(title: "Image augmentation", icon: "slider.horizontal.3") {
                    HStack { EducationInfoButton(topic: "augmentation"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    Toggle("Color and sharpness augmentation", isOn: $trainer.colorAugmentation)
                    if trainer.colorAugmentation {
                        HStack {
                            Text("Brightness ±\(Int(trainer.brightnessAugmentation * 100))%")
                            Slider(value: $trainer.brightnessAugmentation, in: 0...0.5, step: 0.05)
                        }
                        HStack {
                            Text("Contrast ±\(Int(trainer.contrastAugmentation * 100))%")
                            Slider(value: $trainer.contrastAugmentation, in: 0...0.5, step: 0.05)
                        }
                        HStack {
                            Text("Saturation ±\(Int(trainer.saturationAugmentation * 100))%")
                            Slider(value: $trainer.saturationAugmentation, in: 0...0.5, step: 0.05)
                        }
                        HStack {
                            Text("Sharpness +0–\(Int(trainer.sharpnessAugmentation * 100))%")
                            Slider(value: $trainer.sharpnessAugmentation, in: 0...0.5, step: 0.05)
                        }
                        HStack {
                            Text("Hue ±\(Int(trainer.hueAugmentation * 360))°")
                            Slider(value: $trainer.hueAugmentation, in: 0...0.05, step: 0.005)
                        }
                    }
                    Text("One random color adjustment per session per training epoch, shared by every current and historical frame and future-frame target. Validation is unchanged; cached image features remain consistent.")
                        .font(.caption).foregroundStyle(.secondary)
                }.workspaceCell(.medium)
                WorkspacePanel(title: "Target model quality", icon: "brain.head.profile") {
                    Picker("Metric", selection: $trainer.qualityMetric) {
                        Text("Unweighted MSE").tag("mse")
                        Text("Weighted loss").tag("weighted")
                    }
                    HStack {
                        Text("Good enough when loss ≤")
                        TextField("Target loss", value: $trainer.qualityTarget, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 110)
                    }
                    Text("The same target is evaluated separately for validation and training. Validation is the primary quality indicator. Both forecasts use the latest 20 completed epochs (minimum 5).")
                        .font(.caption).foregroundStyle(.secondary)
                }.workspaceCell(.medium)
                WorkspacePanel(title: "Optimization and training parameters", icon: "slider.horizontal.3") {
                    HStack { EducationInfoButton(topic: "batch-size"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    HStack {
                        Text("Recurrent input clip (±)")
                        TextField("1.0", text: $stateClipText)
                            .onChange(of: stateClipText) { _, text in
                                if let value = Double(text.replacingOccurrences(of: ",", with: ".")), value.isFinite && value > 0 { trainer.stateClip = value }
                            }
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 100)
                    }
                    Text("Limits the 8192 state values only when reused as input; the state output remains unrestricted.")
                        .font(.caption).foregroundStyle(.secondary)
                    Picker("Loss function", selection: $trainer.lossMode) {
                        Text("Frequency-weighted MSE (one-hot)").tag("mse")
                        Text("Frequency-weighted MAE (one-hot)").tag("mae")
                        Text("Composite (CE / BCE / Huber)").tag("composite")
                    }
                    Picker("Keyboard loss multiplier", selection: $trainer.actionLossScale) {
                        Text("1×").tag(1.0)
                        Text("10×").tag(10.0)
                        Text("25×").tag(25.0)
                        Text("100× (default)").tag(100.0)
                        Text("200×").tag(200.0)
                    }
                    Picker("Mouse loss multiplier", selection: $trainer.mouseLossScale) {
                        Text("1×").tag(1.0)
                        Text("10×").tag(10.0)
                        Text("100×").tag(100.0)
                        Text("250×").tag(250.0)
                        Text("500× (default)").tag(500.0)
                        Text("1000×").tag(1000.0)
                    }
                    Text("The shared action GRU predicts keyboard and mouse jointly. Default loss weights: keyboard 100×, mouse 500×. Requires fresh training; previous separate-decoder checkpoints cannot be resumed.")
                        .font(.caption).foregroundStyle(.secondary)
                    Picker(trainer.resumeTraining ? "Additional epochs" : "Epochs", selection: $trainer.epochs) {
                        ForEach([5, 10, 20, 50, 100, 150, 200, 250, 300, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000], id: \.self) { n in Text(n.formatted()).tag(n) }
                    }
                    .pickerStyle(.menu)
                    Picker("Batch size", selection: $trainer.batchSize) {
                        ForEach([1,2,4,8,16,32,64,128], id: \.self) { Text(String($0)).tag($0) }
                    }
                    Stepper("Video-only streams per batch: \(trainer.videoStreams)", value: $trainer.videoStreams, in: 0...max(0, trainer.batchSize - 1))
                    Text("Remaining streams prioritize sessions with recorded controls. Video-only sessions require future-frame prediction enabled.")
                        .font(.caption).foregroundStyle(.secondary)
                    Picker("Recurrent backpropagation", selection: $trainer.tbpttFrames) {
                        Text("Detached (1 frame)").tag(1)
                        Text("2 frames").tag(2)
                        Text("3 frames").tag(3)
                        Text("4 frames").tag(4)
                        Text("8 frames").tag(8)
                        Text("16 frames").tag(16)
                    }
                    Text("Backpropagates through consecutive recurrent states, then detaches at each window boundary. Longer windows use more memory.")
                        .font(.caption).foregroundStyle(.secondary)
                    Slider(value: $trainer.totalCacheGiB, in: 0...TrainingController.maximumCacheGiB, step: 4) {
                        Text("Total image RAM cache: \(Int(trainer.totalCacheGiB)) GiB")
                    }
                    Slider(value: $trainer.validationCacheGiB, in: 0...trainer.totalCacheGiB, step: 1) {
                        Text("Validation RAM: \(Int(trainer.validationCacheGiB)) GiB")
                    }
                    .onChange(of: trainer.totalCacheGiB) { _, total in
                        if trainer.validationCacheGiB > total { trainer.validationCacheGiB = total }
                    }
                    Text("Training RAM: \(Int(trainer.totalCacheGiB - trainer.validationCacheGiB)) GiB")
                    Text("Maximum \(Int(TrainingController.maximumCacheGiB)) GiB (80% of installed RAM, rounded down to a multiple of 4 GiB). Default total: 40 GiB. Cache allocations do not include model or temporary tensor memory.")
                        .font(.caption).foregroundStyle(.secondary)
                    Stepper("Prefetch workers: \(trainer.prefetchWorkers)", value: $trainer.prefetchWorkers, in: 1...32)
                    Text("Parallel CPU workers for image loading and preparation. Start with 4 and compare profiler timings.")
                        .font(.caption).foregroundStyle(.secondary)
                    Stepper("Prefetch steps: \(trainer.prefetchSteps)", value: $trainer.prefetchSteps, in: 0...32)
                    Text("Prepares upcoming batched training steps in background CPU memory. Zero disables prefetching.")
                        .font(.caption).foregroundStyle(.secondary)
                    Stepper("Profiling steps: \(trainer.profileSteps)", value: $trainer.profileSteps, in: 0...64)
                    Text("Synchronizes the first training steps to measure stage timings. Zero disables profiling.")
                        .font(.caption).foregroundStyle(.secondary)
                    Stepper("Gradient accumulation frames: \(trainer.sequenceLength)", value: $trainer.sequenceLength, in: 2...32)
                    Text("The 8192-value memory persists across the recording; gradients do not propagate between frames. This controls optimizer update frequency.")
                        .font(.caption).foregroundStyle(.secondary)
                    HStack {
                        EducationLabel(title: "Learning rate", topic: "learning-rate")
                        TextField("Learning rate", text: $learningRateText)
                            .onChange(of: learningRateText) { _, text in
                                if let value = Double(text.replacingOccurrences(of: ",", with: ".")), value.isFinite && value > 0 { trainer.learningRate = value }
                            }
                            .textFieldStyle(.roundedBorder)
                    }
                    HStack {
                        Text("Python executable")
                        TextField("python3", text: $trainer.python)
                            .textFieldStyle(.roundedBorder)
                    }
                }.workspaceCell(.large)
                WorkspacePanel(title: "Overview", icon: "slider.horizontal.3") {
                    Text(trainer.status).font(.callout).textSelection(.enabled)
                    if trainer.dataset.isEmpty || trainer.output.isEmpty { Text("Select a project with a dataset and checkpoint directory before training.").foregroundStyle(.secondary) }
                    Button("Start training", systemImage: "play.fill") { trainer.start() }
                        .buttonStyle(.glassProminent).controlSize(.large)
                        .controlSize(.large)
                        .disabled(trainer.dataset.isEmpty || trainer.output.isEmpty)
                }.workspaceCell(.medium)
            }
            if !trainer.galleryPreviews.isEmpty {
                WorkspacePanel(title: "Preview gallery", icon: "photo") {
                    Button("Open full-screen gallery (\(trainer.galleryPreviews.count) samples)") {
                        showGallery = true
                    }
                }.workspaceCell(.small)
            }
            if let trainInput = trainer.trainingPreviewInput, let trainPredicted = trainer.trainingPreviewPredicted, let trainDifference = trainer.trainingPreviewDifference {
                WorkspacePanel(title: "Training future-frame preview", icon: "photo") {
                    HStack { EducationInfoButton(topic: "future"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                    Text("Training sample · input, predicted future frames, and 2× absolute RGB difference.")
                        .font(.caption).foregroundStyle(.secondary)
                    futurePreview(input: trainInput, predicted: trainPredicted, difference: trainDifference)
                }.workspaceCell(.large)
            }
            if let input = trainer.previewInput, let predicted = trainer.previewPredicted, let difference = trainer.previewDifference {
                WorkspacePanel(title: "Validation future-frame preview", icon: "photo") {
                    Text("Validation sample · input, predicted future frames, and 2× absolute RGB difference.")
                        .font(.caption).foregroundStyle(.secondary)
                    futurePreview(input: input, predicted: predicted, difference: difference)
                }.workspaceCell(.large)
            }
            WorkspacePanel(title: "Inference latency (batch 1)", icon: "clock") {
                    HStack { EducationInfoButton(topic: "latency"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                if let median = trainer.inferenceMedianMs, let p95 = trainer.inferenceP95Ms {
                    Text("Median: \(median.formatted(.number.precision(.fractionLength(1)))) ms · P95: \(p95.formatted(.number.precision(.fractionLength(1)))) ms")
                        .monospacedDigit()
                    Text("Model forward pass on the training device, measured after each epoch with GPU synchronization. Excludes screenshot capture, image decoding and keyboard injection.")
                        .font(.caption).foregroundStyle(.secondary)
                } else {
                    Text("Measured after the first epoch.").foregroundStyle(.secondary)
                }
            }.workspaceCell(.small)
            WorkspacePanel(title: "Training objective (weighted loss)", icon: "chart.xyaxis.line") {
                    HStack { EducationInfoButton(topic: "loss"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                trainingLossCard.frame(height: 340)
                if !dashboard.classification {
                    actionLossCard.frame(height: 320)
                    mouseLossCard.frame(height: 320)
                }
            }.workspaceCell(.large)
            WorkspacePanel(title: "Unweighted MSE (diagnostic)", icon: "slider.horizontal.3") {
                    HStack { EducationInfoButton(topic: "mse"); Text("About this concept").font(.caption).foregroundStyle(.secondary); Spacer() }
                Text("Measured without action-frequency weights. This is not the optimization objective.").font(.caption).foregroundStyle(.secondary)
                mseCard.frame(height: 320)
            }.workspaceCell(.large)
            WorkspacePanel(title: "Process output", icon: "slider.horizontal.3") {
                HStack {
                    Text(trainer.status).foregroundStyle(.secondary)
                    Spacer()
                    Button("Copy all logs") {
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
                .frame(minHeight: 160, maxHeight: 300)
            }.workspaceCell(.large)
        }
        }
        }
        }

    }

    private var dashboard: DashboardMetrics {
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
    }

    private var preprocessingDashboard: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Label("Preprocessing dataset", systemImage: "photo.on.rectangle.angled").font(.title2.bold())
                    Spacer()
                    Button("Stop preprocessing") { mlp.stop() }.buttonStyle(.glassProminent).controlSize(.large).tint(.red)
                }
                Text(mlp.status).foregroundStyle(.secondary)
                progressCard("Preprocessing progress", progress: mlp.phaseProgress,
                    subtitle: "\(mlp.preprocessCompleted) / \(mlp.preprocessTotal) frames")
                HStack {
                    metricValue("Frames per second", mlp.preprocessFPS > 0 ? mlp.preprocessFPS : nil)
                    VStack(alignment: .leading) {
                        Text("Elapsed").font(.caption)
                        Text(etaText(mlp.preprocessElapsed)).monospacedDigit()
                    }.frame(maxWidth: .infinity)
                    VStack(alignment: .leading) {
                        Text("Preprocessing ETA").font(.caption)
                        Text(etaText(mlp.preprocessETA)).monospacedDigit()
                    }.frame(maxWidth: .infinity)
                }
                if !mlp.previews.isEmpty { detectionGallery(mlp.previews) }
                logCard.frame(height: 160)
            }.padding(16)
        }
    }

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
        }.padding(12).background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
    }

    private var trainingDashboard: some View {
        let data = dashboard
        return GeometryReader { area in
            let compact = area.size.height < 680
            let height: CGFloat = compact ? 300 : 360
            WorkspaceSurface {
                GlassEffectContainer(spacing: 12) {
                WorkspaceMosaic(viewport: area.size) {
                    WorkspacePanel(title: "Training control", icon: "slider.horizontal.3") {
                        Label(isTraining ? "Training in progress" : "Training summary", systemImage: isTraining ? "cpu" : "chart.bar.xaxis").font(.title2.bold())
                        Text(data.status).lineLimit(1).foregroundStyle(.secondary)
                        if isTraining {
                            Button("Stop training") { if mlp.running { mlp.stop() } else { trainer.stop() } }
                                .buttonStyle(.glassProminent).controlSize(.large).tint(.red)
                        } else {
                            Button("Back to training settings") { summaryMode = nil }
                            Button("Test model in Play") { selectedTab = 2 }
                                .buttonStyle(.glassProminent).controlSize(.large)
                                .disabled(data.points.isEmpty || !FileManager.default.fileExists(atPath: summaryCheckpoint))
                        }
                    }.workspaceCell(.medium)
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
                    if isTraining { Group {
                        progressCard("Current epoch", progress: data.phaseProgress,
                            subtitle: "Epoch \(data.epoch)/\(data.epochs) · \(data.phase) · ETA \(etaText(data.epochETA))").workspaceCell(.medium)
                        progressCard("Overall progress", progress: data.overallProgress,
                            subtitle: "ETA \(etaText(data.totalETA))").workspaceCell(.medium)
                    } }
                    Group {
                        trainingLossCard.workspaceCell(.large)
                        if data.classification { classifierAccuracyCard.workspaceCell(.large) }
                        if !data.classification {
                            actionLossCard.workspaceCell(.large)
                            mouseLossCard.workspaceCell(.large)
                            mseCard.workspaceCell(.large)
                            previewCard.workspaceCell(.large)
                        }
                    }
                    if data.classification, let path = mlp.predictionPreview, let image = NSImage(contentsOfFile: path) {
                        chartCard("YOLO · recorded vs predicted keyboard state") {
                            Image(nsImage: image).resizable().scaledToFit()
                        }.workspaceCell(.large)
                    }
                    if !data.detectionPreviews.isEmpty { detectionGallery(data.detectionPreviews).workspaceCell(.large) }
                    if !trainer.dataset.isEmpty {
                        InputFrequencyChart(directory: URL(fileURLWithPath: trainer.dataset), selectedKeys: modelMode == "simple" ? mlp.selectedSimpleKeys : (modelMode == "mlp" ? Set(mlp.keys.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }) : nil))
                            .padding(12).glassEffect(in: .rect(cornerRadius: 20)).workspaceCell(.large)
                    }
                    if !data.distributions.isEmpty {
                        chartCard("Keyboard held-state distribution · recorded vs predicted") {
                            KeyboardDistributionChart(keys: data.keys, series: data.distributions)
                        }.workspaceCell(.large)
                    }
                    latestMetricsCard.workspaceCell(.medium)
                    if !data.classification { qualityCard.workspaceCell(.medium) }
                    WorkspacePanel(title: "Process output", icon: "slider.horizontal.3") { logCard }.workspaceCell(.medium)
                }
                }
            }
        }
    }

    private func progressCard(_ title: String, progress: Double, subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(title).font(.headline)
                Spacer()
                Text("\(Int(progress * 100))%").monospacedDigit()
            }
            ProgressView(value: progress)
            Text(subtitle).font(.caption).foregroundStyle(.secondary)
                .lineLimit(1).minimumScaleFactor(0.7)
        }
        .padding(12)
        .frame(maxWidth: .infinity)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.white.opacity(0.09)))
    }

    private func chartCard<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.title3.weight(.semibold))
            content().frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(18)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 24))
    }

    private var latestMetricsCard: some View {
        chartCard("Latest completed epoch · exact metrics") {
            if let p = dashboard.points.last {
                LazyVGrid(columns: Array(repeating: GridItem(.flexible()), count: 4), alignment: .leading) {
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

    private var previewCard: some View {
        chartCard("Future-frame preview") {
            VStack(spacing: 6) {
                if let input = trainer.previewInput, let predicted = trainer.previewPredicted,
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
                    if let median = trainer.inferenceMedianMs, let p95 = trainer.inferenceP95Ms {
                        Text(String(format: "Inference: %.1f ms median · %.1f ms P95", median, p95))
                    } else {
                        Text("Inference benchmark pending")
                    }
                    Spacer()
                    if !trainer.galleryPreviews.isEmpty {
                        Button("Gallery") { showGallery = true }
                    }
                }
                .font(.caption)
            }
        }
    }

    private var qualityCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Target quality").font(.headline)
                Spacer()
                Text(trainer.qualityMetric == "mse" ? "Unweighted MSE" : "Weighted loss")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Goal ≤ \(trainer.qualityTarget.formatted(.number.precision(.significantDigits(3))))")
                .font(.callout).monospacedDigit()
            qualityForecastRow("Validation", forecast: trainer.qualityForecast)
            Divider()
            qualityForecastRow("Training", forecast: trainer.trainingQualityForecast)
            Text("Validation indicates generalization; training is diagnostic. Trend estimates are not guarantees.")
                .font(.caption2).foregroundStyle(.secondary)
        }
        .font(.callout)
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
    }

    private func qualityForecastRow(_ title: String, forecast: QualityForecast) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.subheadline.weight(.semibold))
            switch forecast.outcome {
            case .reached:
                Label("Target reached", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
            case .insufficient:
                Text("Forecast pending · need 5 completed epochs")
                    .foregroundStyle(.secondary)
            case .stalled:
                Text("No finite ETA · loss plateauing or worsening")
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
                Text("Process logs").font(.headline)
                Spacer()
                Button("Copy logs") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(dashboard.logs.joined(separator: "\n"), forType: .string)
                }
                .disabled(trainer.logLines.isEmpty)
            }
            ScrollView {
                Text(dashboard.logs.joined(separator: "\n"))
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 20))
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
}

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
                .frame(minHeight: 180)
                if let best { Text("Best validation: \(number(best.value)) · epoch \(best.epoch)").font(.caption).foregroundStyle(.secondary) }
            }
        }
    }
}
