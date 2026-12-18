import SwiftUI
import Charts

struct EducationTopic: Identifiable {
    let id: String
    let title: String
    enum Category: String, CaseIterable {
        case lesson = "AI lesson"
        case help = "App help"
        case architecture = "Model guide"
        case engineering = "Engineering"
        case evaluation = "Evaluation"
        var icon: String {
            switch self {
            case .lesson: return "book"
            case .help: return "questionmark.circle"
            case .architecture: return "cpu"
            case .engineering: return "gearshape"
            case .evaluation: return "chart.bar"
            }
        }
    }
    var category: Category {
        switch id {
        case "driving-keys", "driving-assistance", "capture-source", "recorded-controls", "quality", "keyboard-classes", "standardized-evaluation": return .help
        case "advanced", "simple", "mlp": return .architecture
        case "prefetch", "cache", "latency", "fps", "resolution", "preprocessing": return .engineering
        case "f1", "precision", "recall", "accuracy", "balanced-accuracy", "frequency-mae", "gap", "distribution": return .evaluation
        default: return .lesson
        }
    }
    var ready: Bool { ["learning-rate", "mse"].contains(id) || EducationLessons.all[id] != nil }
    static let all: [Self] = [
        ("driving-keys","Driving keys"),("driving-assistance","Driving assistance"),("capture-source","Capture source"),("recorded-controls","Recorded controls"),("quality","Target model quality"),("tbptt","Recurrent backpropagation"),("prefetch","Prefetch"),("learning-rate","Learning rate"),("mse","Mean squared error"),("epochs","Epochs"),("batch-size","Batch size"),("gradient-accumulation","Gradient accumulation"),("dropout","Dropout"),("augmentation","Image augmentation"),("initialization","Weight initialization"),("encoder","Visual encoders"),("fusion","Feature fusion"),("gru","GRU and recurrent state"),("advanced","Advanced Vision"),("simple","Simple Vision"),("mlp","YOLO + MLP"),("detector","Object detection and YOLO"),("confidence","Detection confidence"),("balancing","Class imbalance and balancing"),("keyboard-classes","Keyboard state representation"),("checkpoint","Checkpoints and transfer learning"),("loss","Training and validation loss"),("gap","Generalization gap"),("standardized-evaluation","Standardized evaluation"),("f1","Macro and micro F1"),("precision","Precision"),("recall","Recall"),("accuracy","Accuracy and exact match"),("balanced-accuracy","Balanced accuracy"),("frequency-mae","Action frequency MAE"),("latency","Inference latency and throughput"),("fps","Frames per second"),("ocr","Optical character recognition"),("cache","Dataset caching"),("future","Future-frame prediction"),("threshold","Prediction threshold"),("adaptive-threshold","Neuronal firing and adaptive thresholds"),("distribution","Keyboard state distribution"),("preprocessing","Feature preprocessing"),("resolution","Image resolution"),("segmentation","Semantic segmentation"),("iou","Intersection over Union"),("bce","Binary cross-entropy"),("ce","Cross-entropy")
    ].map { Self(id: $0.0, title: $0.1) }
    static let notes: [String: [String]] = [
        "keyboard-classes": ["Only selected keys observed in training targets become output classes.", "For Advanced Vision, the existing checkpoint fixes the keyboard vocabulary when resuming or using full initialization. Start a new run with random, ImageNet or shared-core initialization to change it."],
        "standardized-evaluation": ["Common evaluation results are not available yet. No cross-model ranking is calculated from incompatible losses.", "A shared validation dataset and evaluator are required to compare all three approaches using the same metrics."],
        "augmentation": ["One random color adjustment per session per training epoch, shared by every current and historical frame and future-frame target. Validation is unchanged; cached image features remain consistent.", "The four previews combine negative and positive hue with the minimum and maximum brightness, contrast, saturation and sharpness factors. Sharpness ranges from zero to the selected maximum."],
        "recorded-controls": ["Events are recorded independently of screenshot frequency. Physical keycodes are stored, not typed characters."],
        "capture-source": ["Crop is centered and preserves the selected aspect ratio. Output resolution is configured separately."],
        "fps": ["Process the next available frame immediately after prediction. Recording and correction recording retain their configured FPS."],
        "driving-assistance": ["Requires valid live speedometer OCR. Settings apply when playback starts. Recovery timing follows inference ticks."],
        "driving-keys": ["Arrow keys: ↑ 126, ↓ 125, ← 123, → 124. WASD: W 13, S 1, A 0, D 2. IJKL: I 34, K 40, J 38, L 37.", "Choose a preset or enter four or five custom keycodes in accelerate, brake, left, right, handbrake order. Space (49) is automatically added to four-key configurations. Simultaneous keys are supported. Physical gamepads and joysticks are not supported by this keyboard-only MLP."],
        "detector": ["Parallel image decoding overlaps inference. Ultralytics detectors use batched inference; YOLOPv2 currently processes one image per model call.", "15 boxes per frame, sorted by confidence; only classes actually observed in the dataset remain in the one-hot inputs. Each box has normalized center/size, confidence and presence. YOLOPv2 adds 5 road cross-sections (left/right edge + validity = 15 values). Missing boxes are zero. YOLO weights remain frozen.", "YOLOPv2 converts the road mask to compact boundary samples and lane markings to approximate boxes. Other driving detectors identify traffic objects, not lane geometry. YOLOPv2 uses a dedicated TorchScript adapter and may fall back to CPU on macOS."],
        "balancing": ["Training frames are shuffled every epoch. Balancing randomly limits common held-key and no-key situations to the average frame count of the most common selected keys. Rare keys are preserved. Validation is balanced once and its selected frames remain fixed across epochs."],
        "simple": ["Each screenshot predicts all held keyboard keys at the next screenshot. Vocabulary is extracted from training data."],
        "dropout": ["Training only. Keyboard and mouse history are masked together; previous predictions remain available. Current-frame dropout masks its encoded features without altering the image cache."],
        "encoder": ["Larger encoders can extract richer visual features but increase training time and memory use. Changing encoder architecture requires starting a new model rather than resuming an incompatible checkpoint.", "Defaults preserve the existing architecture. Smaller widths reduce parameters and may improve speed. New widths require a fresh training run; resume restores checkpoint widths.", "Predicts multiple future RGB frames as an auxiliary task. Current training controls describe the future-frame preview as a 64×64 grid; verify exact tensor sizes from the active checkpoint.", "Penalizes low average MAE between randomly paired predictions. Samples new RGB pixel positions each batch. Defaults: weight 0.5, threshold 0.2, 128 pixels. Validation loss is unchanged.", "Six multi-scale frames · shared image encoder · 8192 recurrent features · 30 keyboard/button events + 30 mouse movements"],
        "quality": ["The same target is evaluated separately for validation and training. Validation is the primary quality indicator. Both forecasts use the latest 20 completed epochs (minimum 5)."],
        "gru": ["Limits the 8192 state values only when reused as input; the state output remains unrestricted."],
        "loss": ["A loss function measures prediction error; optimization minimizes this value.", "The shared action GRU predicts keyboard and mouse jointly. Default loss weights: keyboard 100×, mouse 500×. Requires fresh training; previous separate-decoder checkpoints cannot be resumed."],
        "batch-size": ["An epoch is one pass through the training dataset; a batch groups samples for processing.", "Remaining streams prioritize sessions with recorded controls. Video-only sessions require future-frame prediction enabled."],
        "tbptt": ["Backpropagates through consecutive recurrent states, then detaches at each window boundary. Longer windows use more memory."],
        "prefetch": ["Parallel CPU workers for image loading and preparation. Start with 4 and compare profiler timings.", "Prepares upcoming batched training steps in background CPU memory. Zero disables prefetching."],
        "gradient-accumulation": ["Synchronizes the first training steps to measure stage timings. Zero disables profiling.", "Recurrent state persists across a session; backpropagation history is limited separately by the TBPTT window. Accumulation controls optimizer update frequency."]
    ]
    static func find(_ id: String) -> Self { all.first { $0.id == id } ?? Self(id: id, title: id) }
}

struct EducationInfoButton: View {
    let topic: String
    @State private var presented = false
    var body: some View {
        Button { presented = true } label: {
            Image(systemName: "info.circle").foregroundStyle(.secondary)
        }
        .buttonStyle(.borderless)
        .help("Learn about " + EducationTopic.find(topic).title)
        .accessibilityLabel("Learn about " + EducationTopic.find(topic).title)
        .sheet(isPresented: $presented) { EducationSheet(topic: EducationTopic.find(topic)) }
    }
}

struct EducationLabel: View {
    let title: String
    let topic: String
    var body: some View {
        HStack(spacing: 6) { Text(title); EducationInfoButton(topic: topic) }
    }
}

struct EducationLibrary: View {
    @State private var selected: EducationTopic?
    @State private var category: EducationTopic.Category?
    var body: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                WorkspaceHeading(title: "AI Knowledge Base", subtitle: "AI theory, experiments and application guides", icon: "book")
                GlassEffectContainer(spacing: 12) {
                    WorkspaceMosaic(viewport: viewport.size) {
                        WorkspacePanel(title: "Content type", icon: "line.3.horizontal.decrease.circle", compact: true) {
                            Picker("Content type", selection: $category) {
                                Text("All").tag(nil as EducationTopic.Category?)
                                ForEach(EducationTopic.Category.allCases, id: \.self) { item in
                                    Text(item.rawValue).tag(Optional(item))
                                }
                            }.pickerStyle(.menu)
                        }.workspaceCell(.small)
                        ForEach(EducationTopic.all.filter { category == nil || $0.category == category }) { topic in
                            Button { selected = topic } label: {
                                VStack(alignment: .leading, spacing: 6) {
                                    Text(topic.title).font(.headline)
                                    Label(topic.ready ? topic.category.rawValue : "Pending", systemImage: topic.category.icon).font(.caption).foregroundStyle(.secondary)
                                }.frame(maxWidth: .infinity, maxHeight: .infinity)
                            }.buttonStyle(.glass).workspaceSearchable(topic.title + " " + topic.category.rawValue).workspaceCell(.tiny)
                        }
                    }
                }
            }
        }.sheet(item: $selected) { EducationSheet(topic: $0) }
    }
}

struct EducationSheet: View {
    let topic: EducationTopic
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                VStack(alignment: .leading) {
                    Text(topic.title).font(.largeTitle.bold())
                    Label(topic.ready ? topic.category.rawValue : "Content pending", systemImage: topic.category.icon).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Done") { dismiss() }.buttonStyle(.glassProminent).keyboardShortcut(.cancelAction)
            }
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    switch topic.id {
                    case "adaptive-threshold": AdaptiveThresholdLesson()
                    case "learning-rate": LearningRateLesson()
                    case "mse": MSELesson()
                    default:
                        if let lesson = EducationLessons.all[topic.id] {
                            EducationReferenceLesson(topic: topic, lesson: lesson)
                        } else {
                            ContentUnavailableView("Content not yet authored", systemImage: "book.closed", description: Text("No reviewed content is registered for this topic."))
                        }
                    }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }
        }.padding(24).frame(minWidth: 620, idealWidth: 780, minHeight: 480, idealHeight: 680)
    }
}

private struct LearningRateLesson: View {
    @State private var rate = 0.15
    var body: some View {
        Text("Definition").font(.title2.bold())
        Text("The learning rate controls the size of an optimization update. For ordinary gradient descent, the gradient points in the direction of steepest local increase.")
        Text("θₜ₊₁ = θₜ − η ∇L(θₜ)").font(.title2.monospaced()).textSelection(.enabled)
        Text("θ denotes model parameters, η the learning rate, and L the objective. Adaptive optimizers modify this update rule.")
        Text("Interactive example: L(θ) = θ²").font(.title2.bold())
        Slider(value: $rate, in: 0.01...1, step: 0.01) { Text("Learning rate") }
        Text("η = " + rate.formatted(.number.precision(.fractionLength(2))))
        Chart(0...10, id: \.self) { step in
            let theta = 3 * pow(1 - 2 * rate, Double(step))
            LineMark(x: .value("Update", step), y: .value("Loss", theta * theta))
            PointMark(x: .value("Update", step), y: .value("Loss", theta * theta))
        }.chartYScale(domain: 0...9).chartXAxisLabel("Update").chartYAxisLabel("Loss").frame(height: 220)
        Text("For this quadratic, 0 < η < 1 converges; η = 1 oscillates without improvement. This bound is specific to the example, not a universal neural-network rule.")
        Text("In GameAINet, the learning rate is configured before training. This demonstration does not change the actual training configuration.")
        Text("Further reading").font(.title2.bold())
        Link("Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 8 — free official online text", destination: URL(string: "https://www.deeplearningbook.org/")!)
        Link("Buy the book — MIT Press", destination: URL(string: "https://mitpress.mit.edu/9780262035613/deep-learning/")!)
    }
}

private struct MSELesson: View {
    @State private var prediction = 0.5
    var body: some View {
        Text("Definition").font(.title2.bold())
        Text("Mean squared error averages squared differences between predictions and targets.")
        Text("MSE = (1/n) Σᵢ (ŷᵢ − yᵢ)²").font(.title2.monospaced()).textSelection(.enabled)
        Text("n is the number of scalar observations, y the target and ŷ the prediction. Larger errors receive disproportionately greater penalties.")
        Slider(value: $prediction, in: -2...2, step: 0.05) { Text("Prediction") }
        Text("Target = 0 · Prediction = " + prediction.formatted(.number.precision(.fractionLength(2))))
        Chart {
            ForEach(-40...40, id: \.self) { i in
                let x = Double(i) / 20
                LineMark(x: .value("Prediction", x), y: .value("Squared error", x*x))
            }
            PointMark(x: .value("Prediction", prediction), y: .value("Squared error", prediction*prediction)).foregroundStyle(Color.orange).symbolSize(80)
        }.chartXAxisLabel("Prediction").chartYAxisLabel("Squared error").frame(height: 220)
        Text("Squared error: " + (prediction*prediction).formatted(.number.precision(.fractionLength(3))))
        Text("GameAINet reports unweighted MSE as a diagnostic for advanced vision training. Its exact aggregation and target components must be documented from the training implementation before interpreting it across experiments.")
        Text("Further reading").font(.title2.bold())
        Link("Bishop (2006), Pattern Recognition and Machine Learning, Chapter 1 — buy from Springer", destination: URL(string: "https://link.springer.com/book/9780387310732")!)
    }
}

private struct AdaptiveThresholdLesson: View {
    @State private var phase = 0.0
    @State private var base = 0.7
    @State private var score = 0.25
    @State private var age = 0
    private var threshold: Double {
        max(0, min(1, age < 2 ? base + 0.1 * (1 - Double(age)/2) : base - 0.01 * Double(age-2)))
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Biological action potential").font(.title2.bold())
            Text("At rest, a typical neuron is near −70 mV. Ion concentration gradients are maintained by the sodium–potassium pump (three Na⁺ out, two K⁺ in); selective membrane permeability establishes the resting potential. When depolarization reaches threshold, voltage-gated sodium channels open and Na⁺ flows inward. Sodium channels then inactivate and potassium channels open, allowing K⁺ to leave. Repolarization and temporary hyperpolarization follow.")
            Text("Absolute refractory period: inactivated sodium channels prevent another spike. Relative refractory period: a stronger stimulus may be required while potassium conductance remains elevated. These processes usually occur over milliseconds.")
            Slider(value: $phase, in: 0...5, step: 0.01) { Text("Action potential phase") }
            let voltages = [-70.0, -55, 30, -70, -85, -70]
            let index = min(4, Int(phase))
            let voltage = voltages[index] + (voltages[index+1]-voltages[index])*(phase-Double(index))
            GeometryReader { geo in
                ZStack(alignment: .topLeading) {
                    Path { p in
                        for i in voltages.indices {
                            let point = CGPoint(x: geo.size.width * CGFloat(i)/5, y: geo.size.height * CGFloat(40-voltages[i])/130)
                            if i == 0 { p.move(to: point) } else { p.addLine(to: point) }
                        }
                    }.stroke(.blue, lineWidth: 3)
                    Circle().fill(.orange).frame(width: 12,height: 12)
                        .position(x: geo.size.width*phase/5,y: geo.size.height*(40-voltage)/130)
                }
            }.frame(height: 150)
            Text("Membrane potential: \(Int(voltage)) mV · illustrative trace")
            Text(phase < 1 ? "Rest / stimulus" : phase < 2 ? "Na⁺ influx ↑" : phase < 3 ? "K⁺ efflux ↑; Na⁺ channels inactivate" : phase < 4 ? "Hyperpolarization" : "Recovery")
            Button("Animate action potential") {
                phase = 0
                withAnimation(.linear(duration: 3)) { phase = 5 }
            }
            Divider()
            Text("GameAINet adaptive action threshold").font(.title2.bold())
            Text("This is an engineering analogy, not a biophysical neuron simulation. A new action raises the global threshold by 10 percentage points. It recovers in two prediction frames, then falls by one percentage point per inactive frame. At zero, an available keyboard candidate can be selected even with very low confidence. Held keys do not repeatedly reset the threshold.")
            Slider(value: $base, in: 0...1) { Text("Base threshold") }
            Slider(value: $score, in: 0...1) { Text("Candidate confidence") }
            Text("Frame \(age) · threshold \(threshold.formatted(.percent)) · confidence \(score.formatted(.percent))")
            ProgressView(value: threshold)
            Text(score >= threshold ? "Candidate passes threshold" : "Candidate below threshold")
            HStack {
                Button("Next frame") { age += 1 }
                Button("Execute action") { age = 0 }
                Button("Wait 30 frames") { age += 30 }
            }
            Text("Unlike real neurons, prolonged inactivity deliberately lowers the software threshold toward zero to encourage exploration. This can produce incorrect actions.")
        }
    }
}
