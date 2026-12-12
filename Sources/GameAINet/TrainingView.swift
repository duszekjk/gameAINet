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
    @State private var galleryPhase = "train"

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Training approach").font(.headline)
                Picker("Training approach", selection: $modelMode) {
                    Text("Vision + controls (advanced)").tag("vision")
                    Text("YOLO boxes → MLP").tag("mlp")
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .disabled(trainer.running || mlp.running)
            }
            .padding()
            Group {
                if modelMode == "mlp" {
                    MLPTrainingView(controller: mlp, trainer: trainer)
                } else if trainer.running {
                    trainingDashboard
                } else {
                    configurationForm
                }
            }
        }
        .sheet(isPresented: $showGallery) { previewGallery }
        .onAppear {
            learningRateText = String(trainer.learningRate)
            stateClipText = String(trainer.stateClip)
            applyActiveProject()
            trainer.restoreMetrics()
        }
        .onChange(of: trainer.output) { path in
            trainer.restoreMetrics()
            if !selectedProjectID.isEmpty && !path.isEmpty {
                UserDefaults.standard.set(path, forKey: "GameAINet.projectOutput." + selectedProjectID)
            }
        }
        .onChange(of: selectedProjectID) { id in
            applyActiveProject()
        }
    }

    private var configurationForm: some View {
        Form {
            if trainer.running {
                Section("Training status") {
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
                }
            } else {
                Section("Project") {
                    Picker("Project", selection: $projects.selectedProjectID) {
                        Text("Manual selection").tag("")
                        ForEach(projects.projects) { project in
                            Text(project.name).tag(project.id)
                        }
                    }
                }
                Section("Dataset and checkpoints") {
                    HStack {
                        Text(trainer.dataset.isEmpty ? "No dataset selected" : trainer.dataset)
                            .lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Button("Choose dataset…") { chooseFolder { trainer.dataset = $0.path } }
                    }
                    HStack {
                        Text(trainer.output.isEmpty ? "No checkpoint directory" : trainer.output)
                            .lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Button("Choose output…") { chooseFolder { trainer.output = $0.path } }
                    }
                }
                if !trainer.dataset.isEmpty {
                    Section("Dataset input distribution") {
                        InputFrequencyChart(directory: URL(fileURLWithPath: trainer.dataset))
                    }
                }
                Section("EpochSignal · remote training monitor") {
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
                        .onSubmit { _ = trainer.saveEpochSignalToken() }
                    Text("The token is stored in macOS Keychain and passed only to the training process. Uploads are asynchronous and optional.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Section("Network") {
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
                    Toggle("Initialize encoder with pretrained ImageNet weights", isOn: $trainer.usePretrainedWeights)
                    Text("Downloads weights once on first use. Normalization is applied during training and gameplay. Existing checkpoints retain their original initialization.")
                        .font(.caption).foregroundStyle(.secondary)
                    Text("Larger encoders can extract richer visual features but increase training time and memory use. Changing encoder architecture requires starting a new model rather than resuming an incompatible checkpoint.")
                        .font(.caption).foregroundStyle(.secondary)
                    Toggle("Predict four future RGB frames (64×64 grid)", isOn: $trainer.predictFutureFrames)
                    Text("Predicts screenshots +3, +6, +9 and +12, each 32×32. Adds a 4096-unit dense layer, RGB projection and two 3×3 convolutions.")
                        .font(.caption).foregroundStyle(.secondary)
                    Picker("Mouse signal", selection: $trainer.mouseMode) {
                        Text("Automatic detection").tag("auto")
                        Text("Cursor displacement").tag("cursor")
                        Text("Raw mouse delta").tag("raw")
                    }
                    Text("Six multi-scale frames · shared image encoder · 8192 recurrent features · 30 keyboard/button events + 30 mouse movements")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Section("Structured input dropout") {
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
                }
                Section("Image augmentation") {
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
                }
                Section("Target model quality") {
                    Picker("Metric", selection: $trainer.qualityMetric) {
                        Text("Validation unweighted MSE").tag("mse")
                        Text("Validation weighted loss").tag("weighted")
                    }
                    HStack {
                        Text("Good enough when loss ≤")
                        TextField("Target loss", value: $trainer.qualityTarget, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 110)
                    }
                    Text("The target is evaluated against the selected validation metric. Lower is better. The forecast uses the latest 20 completed epochs (minimum 5) and may report a plateau or insufficient data.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Section("Optimization") {
                    HStack {
                        Text("Recurrent input clip (±)")
                        TextField("1.0", text: $stateClipText)
                            .onChange(of: stateClipText) { text in
                                if let value = Double(text.replacingOccurrences(of: ",", with: ".")), value.isFinite && value > 0 { trainer.stateClip = value }
                            }
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 100)
                    }
                    Text("Limits the 8192 state values only when reused as input; the state output remains unrestricted.")
                        .font(.caption).foregroundStyle(.secondary)
                    Picker("Loss function", selection: $trainer.lossMode) {
                        Text("Frequency-weighted MSE (one-hot)").tag("mse")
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
                    Toggle("Resume from latest.pt", isOn: $trainer.resumeTraining)
                    Text(trainer.resumeTraining
                         ? "Epochs specifies additional epochs. Loads model and AdamW optimizer from the selected output folder; keeps existing metrics and previews."
                         : "Starts a new model. Existing checkpoints in the selected output folder will be overwritten.")
                        .font(.caption).foregroundStyle(.secondary)
                    Stepper(trainer.resumeTraining ? "Additional epochs: \(trainer.epochs)" : "Epochs: \(trainer.epochs)", value: $trainer.epochs, in: 1...1000)
                    Picker("Batch size", selection: $trainer.batchSize) {
                        ForEach([1,2,4,8,16,32], id: \.self) { Text(String($0)).tag($0) }
                    }
                    Stepper("Video-only streams per batch: \(trainer.videoStreams)", value: $trainer.videoStreams, in: 0...max(0, trainer.batchSize - 1))
                    Text("Remaining streams prioritize sessions with recorded controls. Video-only sessions require future-frame prediction enabled.")
                        .font(.caption).foregroundStyle(.secondary)
                    Picker("Recurrent backpropagation", selection: $trainer.tbpttFrames) {
                        Text("Detached (1 frame)").tag(1)
                        Text("4 frames").tag(4)
                        Text("8 frames").tag(8)
                        Text("16 frames").tag(16)
                    }
                    Text("Backpropagates through consecutive recurrent states, then detaches at each window boundary. Longer windows use more memory.")
                        .font(.caption).foregroundStyle(.secondary)
                    Slider(value: $trainer.totalCacheGiB, in: 0...TrainingController.maximumCacheGiB, step: 4) {
                        Text("Total image RAM cache: \(Int(trainer.totalCacheGiB)) GiB")
                    }
                    Slider(value: $trainer.validationCacheGiB, in: 0...trainer.totalCacheGiB, step: 4) {
                        Text("Validation RAM: \(Int(trainer.validationCacheGiB)) GiB")
                    }
                    .onChange(of: trainer.totalCacheGiB) { total in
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
                        Text("Learning rate")
                        TextField("Learning rate", text: $learningRateText)
                            .onChange(of: learningRateText) { text in
                                if let value = Double(text.replacingOccurrences(of: ",", with: ".")), value.isFinite && value > 0 { trainer.learningRate = value }
                            }
                            .textFieldStyle(.roundedBorder)
                    }
                    HStack {
                        Text("Python executable")
                        TextField("python3", text: $trainer.python)
                            .textFieldStyle(.roundedBorder)
                    }
                    Button("Start training") { trainer.start() }
                        .disabled(trainer.dataset.isEmpty || trainer.output.isEmpty)
                }
            }
            if !trainer.galleryPreviews.isEmpty {
                Section("Preview gallery") {
                    Button("Open full-screen gallery (\(trainer.galleryPreviews.count) samples)") {
                        showGallery = true
                    }
                }
            }
            if let trainInput = trainer.trainingPreviewInput, let trainPredicted = trainer.trainingPreviewPredicted, let trainDifference = trainer.trainingPreviewDifference {
                Section("Training future-frame preview") {
                    Text("Training sample · input, predicted future frames, and 2× absolute RGB difference.")
                        .font(.caption).foregroundStyle(.secondary)
                    futurePreview(input: trainInput, predicted: trainPredicted, difference: trainDifference)
                }
            }
            if let input = trainer.previewInput, let predicted = trainer.previewPredicted, let difference = trainer.previewDifference {
                Section("Validation future-frame preview") {
                    Text("Validation sample · input, predicted future frames, and 2× absolute RGB difference.")
                        .font(.caption).foregroundStyle(.secondary)
                    futurePreview(input: input, predicted: predicted, difference: difference)
                }
            }
            Section("Inference latency (batch 1)") {
                if let median = trainer.inferenceMedianMs, let p95 = trainer.inferenceP95Ms {
                    Text("Median: \(median.formatted(.number.precision(.fractionLength(1)))) ms · P95: \(p95.formatted(.number.precision(.fractionLength(1)))) ms")
                        .monospacedDigit()
                    Text("Model forward pass on the training device, measured after each epoch with GPU synchronization. Excludes screenshot capture, image decoding and keyboard injection.")
                        .font(.caption).foregroundStyle(.secondary)
                } else {
                    Text("Measured after the first epoch.").foregroundStyle(.secondary)
                }
            }
            Section("Training objective (weighted loss)") {
                if trainer.points.isEmpty {
                    Text("Loss curves will appear after the first epoch.")
                        .foregroundStyle(.secondary)
                } else {
                    Chart {
                        ForEach(trainer.points) { p in
                            LineMark(x: .value("Epoch",p.epoch),y: .value("Loss",p.train))
                                .foregroundStyle(by: .value("Series","Train"))
                            LineMark(x: .value("Epoch",p.epoch),y: .value("Loss",p.validation))
                                .foregroundStyle(by: .value("Series","Validation"))
                        }
                    }
                    .chartXAxis { AxisMarks(values: .automatic(desiredCount: 20)) { AxisGridLine(); AxisTick(); AxisValueLabel() } }
                    .chartYAxis { AxisMarks(values: .automatic(desiredCount: 20)) { AxisGridLine(); AxisTick(); AxisValueLabel() } }
                    .frame(height: 380)
                    Text("Keyboard and mouse loss · training vs validation")
                        .font(.subheadline)
                    Chart {
                        ForEach(trainer.points) { p in
                            if let value = p.trainKeyboard {
                                LineMark(x: .value("Epoch",p.epoch),y: .value("Loss",value))
                                    .foregroundStyle(by: .value("Series","Keyboard · Train"))
                            }
                            LineMark(x: .value("Epoch",p.epoch),y: .value("Loss",p.keyboard))
                                .foregroundStyle(by: .value("Series","Keyboard · Validation"))
                            if let value = p.trainMouse {
                                LineMark(x: .value("Epoch",p.epoch),y: .value("Loss",value))
                                    .foregroundStyle(by: .value("Series","Mouse · Train"))
                            }
                            LineMark(x: .value("Epoch",p.epoch),y: .value("Loss",p.mouse))
                                .foregroundStyle(by: .value("Series","Mouse · Validation"))
                        }
                    }
                    .chartXAxis { AxisMarks(values: .automatic(desiredCount: 20)) { AxisGridLine(); AxisTick(); AxisValueLabel() } }
                    .chartYAxis { AxisMarks(values: .automatic(desiredCount: 20)) { AxisGridLine(); AxisTick(); AxisValueLabel() } }
                    .frame(height: 300)
                    if let p = trainer.points.last {
                        Text("Epoch \(p.epoch) · train \(p.train.formatted(.number.precision(.fractionLength(4)))) · validation \(p.validation.formatted(.number.precision(.fractionLength(4))))")
                            .font(.caption).monospacedDigit()
                    }
                }
            }
            Section("Unweighted MSE (diagnostic)") {
                Text("Measured on the same model outputs without action-frequency weights. This is not the optimization objective.")
                    .font(.caption).foregroundStyle(.secondary)
                if trainer.points.contains(where: { $0.trainMSE != nil }) {
                    Chart {
                        ForEach(trainer.points) { point in
                            if let value = point.trainMSE {
                                LineMark(x: .value("Epoch", point.epoch), y: .value("MSE", value))
                                    .foregroundStyle(by: .value("Series", "Train"))
                            }
                            if let value = point.validationMSE {
                                LineMark(x: .value("Epoch", point.epoch), y: .value("MSE", value))
                                    .foregroundStyle(by: .value("Series", "Validation"))
                            }
                        }
                    }
                    .frame(height: 300)
                } else {
                    Text("Available after the first epoch of a new training run.")
                        .foregroundStyle(.secondary)
                }
            }
            Section("Process output") {
                HStack {
                    Text(trainer.status).foregroundStyle(.secondary)
                    Spacer()
                    Button("Copy all logs") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(trainer.logLines.joined(separator: "\n"), forType: .string)
                    }
                    .disabled(trainer.logLines.isEmpty)
                }
                ScrollView {
                    Text(trainer.logLines.joined(separator: "\n"))
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(minHeight: 160, maxHeight: 300)
            }
        }
        .formStyle(.grouped)
    }

    private var trainingDashboard: some View {
        GeometryReader { area in
            let wide = area.size.width >= 780
            let compact = area.size.height < 680
            VStack(spacing: compact ? 6 : 10) {
                HStack {
                    Label("Training in progress", systemImage: "cpu").font(.title2.bold())
                    Text(trainer.status).lineLimit(1).foregroundStyle(.secondary)
                    Spacer()
                    Button("Stop training") { trainer.stop() }
                        .buttonStyle(.borderedProminent).tint(.red)
                }
                HStack(spacing: 10) {
                    progressCard("Current epoch", progress: trainer.phaseProgress,
                                 subtitle: "Epoch \(trainer.currentEpoch)/\(trainer.targetEpoch) · \(trainer.phase) · ETA \(etaText(trainer.epochETA))")
                    progressCard("Overall progress", progress: trainer.overallProgress,
                                 subtitle: "ETA \(etaText(trainer.totalETA))")
                }
                if wide {
                    HStack(spacing: 10) {
                        trainingLossCard.frame(maxWidth: .infinity, maxHeight: .infinity)
                        actionLossCard.frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                    .frame(maxHeight: .infinity)
                    HStack(spacing: 10) {
                        mseCard.frame(maxWidth: .infinity, maxHeight: .infinity)
                        previewCard.frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                    .frame(maxHeight: .infinity)
                } else {
                    trainingLossCard.frame(maxWidth: .infinity, maxHeight: .infinity)
                    actionLossCard.frame(maxWidth: .infinity, maxHeight: .infinity)
                    HStack(spacing: 10) {
                        mseCard.frame(maxWidth: .infinity, maxHeight: .infinity)
                        previewCard.frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                    .frame(maxHeight: .infinity)
                }
                qualityCard
                    .frame(height: compact ? 90 : (wide ? 118 : 125))
                logCard.frame(height: compact ? 90 : (wide ? 140 : 160))
            }
            .padding(compact ? 7 : 12)
            .frame(width: area.size.width, height: area.size.height)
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
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))
    }

    private func chartCard<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.headline)
            content().frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))
    }

    private var trainingLossCard: some View {
        chartCard("Weighted objective · training / validation") {
            if trainer.points.isEmpty {
                Text("Loss curves available after epoch 1").foregroundStyle(.secondary)
            } else {
                Chart {
                    ForEach(trainer.points) { p in
                        LineMark(x: .value("Epoch", p.epoch), y: .value("Loss", p.train))
                            .foregroundStyle(by: .value("Series", "Train"))
                        LineMark(x: .value("Epoch", p.epoch), y: .value("Loss", p.validation))
                            .foregroundStyle(by: .value("Series", "Validation"))
                    }
                }
            }
        }
    }

    private var actionLossCard: some View {
        chartCard("Keyboard and mouse · training / validation") {
            if trainer.points.isEmpty {
                Text("Action loss curves available after epoch 1").foregroundStyle(.secondary)
            } else {
                Chart {
                    ForEach(trainer.points) { p in
                        if let value = p.trainKeyboard {
                            LineMark(x: .value("Epoch", p.epoch), y: .value("Loss", value))
                                .foregroundStyle(by: .value("Series", "Keyboard train"))
                        }
                        LineMark(x: .value("Epoch", p.epoch), y: .value("Loss", p.keyboard))
                            .foregroundStyle(by: .value("Series", "Keyboard validation"))
                        if let value = p.trainMouse {
                            LineMark(x: .value("Epoch", p.epoch), y: .value("Loss", value))
                                .foregroundStyle(by: .value("Series", "Mouse train"))
                        }
                        LineMark(x: .value("Epoch", p.epoch), y: .value("Loss", p.mouse))
                            .foregroundStyle(by: .value("Series", "Mouse validation"))
                    }
                }
            }
        }
    }

    private var mseCard: some View {
        chartCard("Unweighted MSE · diagnostic") {
            if trainer.points.contains(where: { $0.trainMSE != nil }) {
                Chart {
                    ForEach(trainer.points) { p in
                        if let value = p.trainMSE {
                            LineMark(x: .value("Epoch", p.epoch), y: .value("MSE", value))
                                .foregroundStyle(by: .value("Series", "Train"))
                        }
                        if let value = p.validationMSE {
                            LineMark(x: .value("Epoch", p.epoch), y: .value("MSE", value))
                                .foregroundStyle(by: .value("Series", "Validation"))
                        }
                    }
                }
            } else {
                Text("Available after epoch 1").foregroundStyle(.secondary)
            }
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
        let forecast = trainer.qualityForecast
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Target quality").font(.headline)
                Spacer()
                Text(trainer.qualityMetric == "mse" ? "Validation MSE" : "Weighted validation loss")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Goal ≤ \(trainer.qualityTarget.formatted(.number.precision(.significantDigits(3))))")
                .font(.callout).monospacedDigit()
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
                Text("Estimated: \(remaining) more epochs")
                    .font(.headline).monospacedDigit()
                if let seconds = forecast.secondsRemaining {
                    Text("Time to target: \(etaText(seconds))")
                        .monospacedDigit()
                } else {
                    Text("Time estimate available after a completed epoch")
                        .foregroundStyle(.secondary)
                }
            }
            Text("Recent trend estimate, not a guarantee")
                .font(.caption2).foregroundStyle(.secondary)
        }
        .font(.callout)
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))
    }

    private var logCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Process logs").font(.headline)
                Spacer()
                Button("Copy logs") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(trainer.logLines.joined(separator: "\n"), forType: .string)
                }
                .disabled(trainer.logLines.isEmpty)
            }
            ScrollView {
                Text(trainer.logLines.joined(separator: "\n"))
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 12))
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
        if let saved = UserDefaults.standard.string(forKey: "GameAINet.projectOutput." + selectedProjectID), !saved.isEmpty {
            trainer.output = saved
        } else {
            // Legacy projects may not have an output path saved yet. Do not invent one.
            trainer.output = ""
        }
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

    private func chooseFolder(_ update: (URL) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url { update(url) }
    }
}


// Deliberately separate from TrainingController: never modifies the advanced model
// configuration, image checkpoints, or trainer's running process.
@MainActor
final class MLPTrainingController: ObservableObject {
    @Published var detector = UserDefaults.standard.string(forKey: "GameAINet.mlp.detector") ?? "bdd11n" {
        didSet { UserDefaults.standard.set(detector, forKey: "GameAINet.mlp.detector") }
    }
    @Published var customWeights = UserDefaults.standard.string(forKey: "GameAINet.mlp.weights") ?? "" {
        didSet { UserDefaults.standard.set(customWeights, forKey: "GameAINet.mlp.weights") }
    }
    @Published var confidence = UserDefaults.standard.object(forKey: "GameAINet.mlp.confidence") as? Double ?? 0.25 {
        didSet { UserDefaults.standard.set(confidence, forKey: "GameAINet.mlp.confidence") }
    }
    @Published var keys = UserDefaults.standard.string(forKey: "GameAINet.mlp.keys") ?? "126,125,123,124" {
        didSet { UserDefaults.standard.set(keys, forKey: "GameAINet.mlp.keys") }
    }
    @Published var hidden = UserDefaults.standard.string(forKey: "GameAINet.mlp.hidden") ?? "256,128" {
        didSet { UserDefaults.standard.set(hidden, forKey: "GameAINet.mlp.hidden") }
    }
    @Published var dropout = UserDefaults.standard.object(forKey: "GameAINet.mlp.dropout") as? Double ?? 0.1 {
        didSet { UserDefaults.standard.set(dropout, forKey: "GameAINet.mlp.dropout") }
    }
    @Published var epochs = UserDefaults.standard.object(forKey: "GameAINet.mlp.epochs") as? Int ?? 20 {
        didSet { UserDefaults.standard.set(epochs, forKey: "GameAINet.mlp.epochs") }
    }
    @Published var batch = UserDefaults.standard.object(forKey: "GameAINet.mlp.batch") as? Int ?? 64 {
        didSet { UserDefaults.standard.set(batch, forKey: "GameAINet.mlp.batch") }
    }
    @Published var learningRate = UserDefaults.standard.object(forKey: "GameAINet.mlp.lr") as? Double ?? 0.001 {
        didSet { UserDefaults.standard.set(learningRate, forKey: "GameAINet.mlp.lr") }
    }
    @Published private(set) var running = false
    @Published private(set) var status = "Ready"
    @Published private(set) var progress = 0.0
    @Published private(set) var trainLoss: Double?
    @Published private(set) var validationLoss: Double?
    @Published private(set) var validationAccuracy: Double?
    @Published private(set) var lines: [String] = []

    private var process: Process?
    private var pipe: Pipe?
    private var buffer = Data()

    func start(command: String, dataset: String, output: String, python: String) {
        guard !running else { return }
        guard !dataset.isEmpty && !output.isEmpty else {
            status = "Choose a recording dataset and an output directory."
            return
        }
        guard let codes = parseCodes(keys), codes.count == 4 else {
            status = "Enter four distinct macOS keycodes separated by commas."
            return
        }
        guard !hidden.split(separator: ",").isEmpty,
              hidden.split(separator: ",").allSatisfy({ part in
                  guard let size = Int(part.trimmingCharacters(in: .whitespaces)) else { return false }
                  return (1...2048).contains(size)
              }),
              (0..<1).contains(dropout), learningRate > 0 else {
            status = "Invalid MLP hidden layer sizes, dropout, or learning rate."
            return
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let script = root.appendingPathComponent("training/mlp_pipeline.py")
        guard FileManager.default.fileExists(atPath: script.path) else {
            status = "Missing script: \(script.path)"
            return
        }
        let interpreter = python == ".venv/bin/python"
            ? root.appendingPathComponent(".venv/bin/python").path : python
        guard FileManager.default.isExecutableFile(atPath: interpreter) else {
            status = "Python executable not found. Run bash training/setup.sh and install training/mlp-requirements.txt."
            return
        }
        let worker = Process()
        let outputPipe = Pipe()
        worker.executableURL = URL(fileURLWithPath: interpreter)
        worker.arguments = ["-u", script.path, command,
                            "--dataset", dataset, "--output", output,
                            "--detector", detector, "--confidence", String(confidence),
                            "--keys", keys, "--hidden", hidden,
                            "--epochs", String(epochs), "--batch", String(batch),
                            "--lr", String(learningRate), "--dropout", String(dropout)]
        if detector == "custom" { worker.arguments?.append(contentsOf: ["--weights", customWeights]) }
        worker.standardOutput = outputPipe
        worker.standardError = outputPipe
        process = worker
        pipe = outputPipe
        buffer = Data()
        progress = 0
        lines = []
        trainLoss = nil
        validationLoss = nil
        validationAccuracy = nil
        do {
            try worker.run()
            running = true
            status = command == "prepare" ? "Preprocessing YOLO features…" : "Preprocessing and training MLP…"
            outputPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let bytes = handle.availableData
                guard !bytes.isEmpty else { return }
                Task { @MainActor in self?.consume(bytes) }
            }
            worker.terminationHandler = { [weak self] finished in
                Task { @MainActor in
                    self?.pipe?.fileHandleForReading.readabilityHandler = nil
                    self?.running = false
                    self?.status = finished.terminationStatus == 0 ? "Completed" :
                        "Stopped (exit \(finished.terminationStatus)); see process output"
                    self?.process = nil
                }
            }
        } catch {
            process = nil
            status = "Could not launch Python: \(error.localizedDescription)"
        }
    }

    private func parseCodes(_ text: String) -> [Int]? {
        let parsed = text.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard parsed.count == 4, Set(parsed).count == 4,
              parsed.allSatisfy({ (0..<256).contains($0) }) else { return nil }
        return parsed
    }

    private func consume(_ data: Data) {
        buffer.append(data)
        while let boundary = buffer.firstIndex(of: 10) {
            let item = Data(buffer.prefix(upTo: boundary))
            buffer.removeSubrange(...boundary)
            let message = String(decoding: item, as: UTF8.self)
            guard !message.isEmpty else { continue }
            if let json = try? JSONSerialization.jsonObject(with: item) as? [String: Any] {
                switch json["kind"] as? String {
                case "progress":
                    let count = json["completed"] as? Double ?? Double(json["completed"] as? Int ?? 0)
                    let total = json["total"] as? Double ?? Double(json["total"] as? Int ?? 1)
                    progress = min(1, count / max(1, total))
                    status = "Preprocessing YOLO: \(Int(count)) / \(Int(total)) frames"
                case "epoch":
                    let current = json["epoch"] as? Int ?? 0
                    let total = json["total"] as? Int ?? 1
                    progress = min(1, Double(current) / Double(max(1, total)))
                    trainLoss = json["train_loss"] as? Double
                    validationLoss = json["val_loss"] as? Double
                    validationAccuracy = json["accuracy"] as? Double
                    status = "MLP epoch \(current)/\(total)"
                    lines.append(String(format: "Epoch %d/%d — train %.4f, validation %.4f, accuracy %.1f%%",
                        current, total, trainLoss ?? 0, validationLoss ?? 0,
                        (validationAccuracy ?? 0) * 100))
                case "prepared":
                    lines.append("Prepared \(json["frames"] ?? 0) frames, \(json["features"] ?? 0) inputs.")
                case "info", "done", "error":
                    lines.append(json["message"] as? String ?? message)
                default: lines.append(message)
                }
            } else {
                lines.append(message)
            }
            if lines.count > 80 { lines.removeFirst(lines.count - 80) }
        }
    }

    func stop() { if process?.isRunning == true { status = "Stopping…"; process?.interrupt() } }
    func stopForWindowClose() { if process?.isRunning == true { process?.terminate() } }
}

private struct MLPTrainingView: View {
    @ObservedObject var controller: MLPTrainingController
    @ObservedObject var trainer: TrainingController

    var body: some View {
        Form {
            Section("Dataset and output") {
                HStack {
                    Text(trainer.dataset.isEmpty ? "No dataset selected" : trainer.dataset)
                        .lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Button("Choose recordings…") { chooseFolder { trainer.dataset = $0.path } }
                }
                HStack {
                    Text(trainer.output.isEmpty ? "No output selected" : trainer.output)
                        .lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Button("Choose output…") { chooseFolder { trainer.output = $0.path } }
                }
                Text("The original frames and advanced best.pt/latest.pt are never modified. MLP files are stored under output/mlp/.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Frozen pretrained YOLO (feature preprocessing)") {
                Picker("Detector", selection: $controller.detector) {
                    Text("Driving: YOLOPv2 (objects + road + lanes)").tag("yolopv2")
                    Text("Driving: BDD100K YOLO11 Nano").tag("bdd11n")
                    Text("Driving: BDD100K YOLO11 Small").tag("bdd11s")
                    Text("Driving: CARLA YOLO11 Small").tag("carla11s")
                    Text("General: YOLO11 Nano (COCO)").tag("yolo11n")
                    Text("General: YOLO11 Small (COCO)").tag("yolo11s")
                    Text("General: YOLOv8 Nano (COCO)").tag("yolov8n")
                    Text("General: YOLOv8 Small (COCO)").tag("yolov8s")
                    Text("General: YOLO26 Nano (COCO)").tag("yolo26n")
                    Text("Custom pretrained Ultralytics weights…").tag("custom")
                }
                if controller.detector == "custom" {
                    TextField("Absolute .pt weights file", text: $controller.customWeights)
                        .textFieldStyle(.roundedBorder)
                }
                HStack {
                    Text("Minimum confidence: \(Int(controller.confidence * 100))%")
                    Slider(value: $controller.confidence, in: 0.05...0.9, step: 0.05)
                }
                Text("15 boxes per frame, sorted by confidence; only classes actually observed in the dataset remain in the one-hot inputs. Each box has normalized center/size, confidence and presence. YOLOPv2 adds 5 road cross-sections (left/right edge + validity = 15 values). Missing boxes are zero. YOLO weights remain frozen.")
                    .font(.caption).foregroundStyle(.secondary)
                Text("YOLOPv2 converts the road mask to compact boundary samples and lane markings to approximate boxes. Other driving detectors identify traffic objects, not lane geometry. YOLOPv2 uses a dedicated TorchScript adapter and may fall back to CPU on macOS.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Dense MLP") {
                TextField("Hidden units (comma-separated)", text: $controller.hidden)
                    .textFieldStyle(.roundedBorder)
                Picker("Dropout", selection: $controller.dropout) {
                    ForEach([0.0, 0.1, 0.2, 0.3, 0.5], id: \.self) { value in
                        Text("\(Int(value * 100))%").tag(value)
                    }
                }
                Stepper("Epochs: \(controller.epochs)", value: $controller.epochs, in: 1...1000)
                Picker("Batch size", selection: $controller.batch) {
                    ForEach([16,32,64,128,256], id: \.self) { n in
                        Text(String(n)).tag(n)
                    }
                }
                HStack {
                    Text("Learning rate")
                    TextField("0.001", value: $controller.learningRate, format: .number)
                        .textFieldStyle(.roundedBorder)
                }
                TextField("Accelerate, brake, left, right (macOS keycodes)", text: $controller.keys)
                    .textFieldStyle(.roundedBorder)
                Text("Default keycodes: ↑ 126, ↓ 125, ← 123, → 124. Outputs are four independent held-key probabilities, allowing simultaneous keys.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Preprocessing and training") {
                HStack {
                    Button("Preprocess dataset") {
                        controller.start(command: "prepare", dataset: trainer.dataset, output: trainer.output, python: trainer.python)
                    }
                    Button("Train MLP") {
                        controller.start(command: "train", dataset: trainer.dataset, output: trainer.output, python: trainer.python)
                    }
                    .buttonStyle(.borderedProminent)
                }
                .disabled(trainer.dataset.isEmpty || trainer.output.isEmpty || controller.running)
                if controller.running {
                    Button("Stop preprocessing/training") { controller.stop() }
                }
                if controller.running { ProgressView(value: controller.progress) }
                Text(controller.status).font(.caption)
                if let loss = controller.validationLoss, let train = controller.trainLoss {
                    LabeledContent("Training loss", value: String(format: "%.5f", train))
                    LabeledContent("Validation loss", value: String(format: "%.5f", loss))
                }
                if let accuracy = controller.validationAccuracy {
                    LabeledContent("Validation key accuracy", value: String(format: "%.1f%%", accuracy * 100))
                }
                Text("Run once: .venv/bin/python -m pip install -r training/mlp-requirements.txt. On Apple Silicon, PyTorch uses MPS when available.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if !controller.lines.isEmpty {
                Section("Process output") {
                    ForEach(controller.lines.indices, id: \.self) { index in
                        Text(controller.lines[index]).font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                    }
                }
            }
        }
        .formStyle(.grouped)
    }

    private func chooseFolder(_ update: (URL) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { update(url) }
    }
}
