import SwiftUI
import Charts

struct EducationTopic: Identifiable {
    let id: String
    let title: String
    var ready: Bool { ["learning-rate", "mse"].contains(id) || Self.notes[id] != nil }
    static let all: [Self] = [
        ("quality","Target model quality"),("tbptt","Recurrent backpropagation"),("prefetch","Prefetch"),("learning-rate","Learning rate"),("mse","Mean squared error"),("epochs","Epochs"),("batch-size","Batch size"),("gradient-accumulation","Gradient accumulation"),("dropout","Dropout"),("augmentation","Image augmentation"),("initialization","Weight initialization"),("encoder","Visual encoders"),("fusion","Feature fusion"),("gru","GRU and recurrent state"),("advanced","Advanced Vision"),("simple","Simple Vision"),("mlp","YOLO + MLP"),("detector","Object detection and YOLO"),("confidence","Detection confidence"),("balancing","Class imbalance and balancing"),("keyboard-classes","Keyboard state representation"),("checkpoint","Checkpoints and transfer learning"),("loss","Training and validation loss"),("gap","Generalization gap"),("f1","Macro and micro F1"),("precision","Precision"),("recall","Recall"),("accuracy","Accuracy and exact match"),("balanced-accuracy","Balanced accuracy"),("frequency-mae","Action frequency MAE"),("latency","Inference latency and throughput"),("fps","Frames per second"),("ocr","Optical character recognition"),("cache","Dataset caching"),("future","Future-frame prediction"),("threshold","Prediction threshold"),("distribution","Keyboard state distribution"),("preprocessing","Feature preprocessing"),("resolution","Image resolution"),("segmentation","Semantic segmentation"),("iou","Intersection over Union"),("bce","Binary cross-entropy"),("ce","Cross-entropy")
    ].map { Self(id: $0.0, title: $0.1) }
    static let notes: [String: [String]] = [
        "quality": ["The same target is evaluated separately for validation and training. Validation is the primary quality indicator. Both forecasts use the latest 20 completed epochs (minimum 5)."],
        "gru": ["Limits the 8192 state values only when reused as input; the state output remains unrestricted."],
        "loss": ["A loss function measures prediction error; optimization minimizes this value.", "The shared action GRU predicts keyboard and mouse jointly. Default loss weights: keyboard 100×, mouse 500×. Requires fresh training; previous separate-decoder checkpoints cannot be resumed."],
        "batch-size": ["An epoch is one pass through the training dataset; a batch groups samples for processing.", "Remaining streams prioritize sessions with recorded controls. Video-only sessions require future-frame prediction enabled."],
        "tbptt": ["Backpropagates through consecutive recurrent states, then detaches at each window boundary. Longer windows use more memory."],
        "prefetch": ["Parallel CPU workers for image loading and preparation. Start with 4 and compare profiler timings.", "Prepares upcoming batched training steps in background CPU memory. Zero disables prefetching."],
        "gradient-accumulation": ["Synchronizes the first training steps to measure stage timings. Zero disables profiling.", "The 8192-value memory persists across the recording; gradients do not propagate between frames. This controls optimizer update frequency."]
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
    @State private var query = ""
    @State private var selected: EducationTopic?
    var body: some View {
        GeometryReader { viewport in
            WorkspaceSurface {
                WorkspaceHeading(title: "AI Knowledge Base", subtitle: "Theory and practical experiments", icon: "book")
                GlassEffectContainer(spacing: 12) {
                    WorkspaceMosaic(viewport: viewport.size) {
                        WorkspacePanel(title: "Search", icon: "slider.horizontal.3") {
                            TextField("Search concepts", text: $query).textFieldStyle(.roundedBorder)
                        }.workspaceCell(.small)
                        ForEach(EducationTopic.all.filter { query.isEmpty || $0.title.localizedCaseInsensitiveContains(query) }) { topic in
                            Button { selected = topic } label: {
                                VStack(alignment: .leading, spacing: 6) {
                                    Text(topic.title).font(.headline)
                                    Text(topic.ready ? "Example" : "Pending").font(.caption).foregroundStyle(.secondary)
                                }.frame(maxWidth: .infinity, maxHeight: .infinity)
                            }.buttonStyle(.glass).workspaceCell(.tiny)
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
                    Text(topic.ready ? "Educational example" : "Content pending").foregroundStyle(.secondary)
                }
                Spacer()
                Button("Done") { dismiss() }.buttonStyle(.glassProminent).keyboardShortcut(.cancelAction)
            }
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    switch topic.id {
                    case "learning-rate": LearningRateLesson()
                    case "mse": MSELesson()
                    default:
                        if let notes = EducationTopic.notes[topic.id] {
                            ForEach(notes, id: \.self) { note in Text(note) }
                        } else {
                            ContentUnavailableView("Lesson not yet authored", systemImage: "book.closed", description: Text("This topic is registered for future educational content."))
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
        Text("Further reading: Goodfellow, Bengio and Courville, Deep Learning (2016), Chapter 8.").font(.caption)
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
        Text("Further reading: Bishop, Pattern Recognition and Machine Learning (2006), Chapter 1.").font(.caption)
    }
}
