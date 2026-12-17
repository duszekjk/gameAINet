import SwiftUI
import AppKit

/// Student edition: preprocessing only. The existing model trainers remain in the source
/// tree for instructor versions, but none is exposed in the student interface.
struct StudentPreprocessingView: View {
    @ObservedObject var trainer: TrainingController
    @ObservedObject var mlp: MLPTrainingController

    private var ready: Bool {
        !trainer.dataset.isEmpty && !trainer.output.isEmpty && !mlp.running
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                WorkspaceHeading(title: "Dataset preprocessing",
                                 subtitle: "Generate YOLO detections, road geometry and speed features for Google Colab",
                                 icon: "photo.on.rectangle.angled",
                                 status: mlp.status,
                                 running: mlp.running)

                GroupBox("Recording dataset and output") {
                    VStack(alignment: .leading, spacing: 10) {
                        TrainingDirectoryRow(title: "Recording dataset", path: $trainer.dataset)
                        TrainingDirectoryRow(title: "Preprocessed features", path: $trainer.output)
                    }.padding(8)
                }

                GroupBox("Object detection and road segmentation") {
                    VStack(alignment: .leading, spacing: 10) {
                        Picker("Detector", selection: $mlp.detector) {
                            Text("Fine-tuned YOLO26s-sem 256 + YOLO26n 512").tag("yolo26roadft")
                            Text("Original YOLO26s-sem 256 + YOLO26n 512").tag("yolo26road")
                            Text("YOLOPv2").tag("yolopv2")
                            Text("YOLO11 + PIDNet-S").tag("pidnet")
                            Text("BDD100K YOLO11 Nano").tag("bdd11n")
                            Text("BDD100K YOLO11 Small").tag("bdd11s")
                            Text("CARLA YOLO11 Small").tag("carla11s")
                            Text("YOLO11 Nano (COCO)").tag("yolo11n")
                            Text("YOLO11 Small (COCO)").tag("yolo11s")
                            Text("YOLOv8 Nano (COCO)").tag("yolov8n")
                            Text("YOLOv8 Small (COCO)").tag("yolov8s")
                            Text("YOLO26 Nano (COCO)").tag("yolo26n")
                            Text("Custom Ultralytics weights").tag("custom")
                        }
                        if mlp.detector == "custom" {
                            TextField("Absolute path to custom .pt weights", text: $mlp.customWeights)
                        }
                        HStack {
                            Text("Minimum confidence: \(Int(mlp.confidence * 100))%")
                            Slider(value: $mlp.confidence, in: 0.05...0.9, step: 0.05)
                        }
                        Stepper("Image loading workers: \(mlp.detectionWorkers)", value: $mlp.detectionWorkers, in: 1...64)
                        Stepper("Detection batch: \(mlp.detectionBatch)", value: $mlp.detectionBatch, in: 1...512)
                    }.padding(8)
                }
                .disabled(mlp.running)

                GroupBox("Recorded driving actions") {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Ordered keycodes: accelerate, brake, left, right, optional handbrake. Use the same input mapping in Play.")
                            .foregroundStyle(.secondary)
                        HStack {
                            Button("Arrow keys") { mlp.keys = "126,125,123,124,49" }
                            Button("WASD") { mlp.keys = "13,1,0,2,49" }
                            Button("IJKL") { mlp.keys = "34,40,38,37,49" }
                        }
                        TextField("Driving keycodes", text: $mlp.keys)
                    }.padding(8)
                }.disabled(mlp.running)

                HStack {
                    Button("Preprocess dataset") {
                        mlp.start(command: "prepare", dataset: trainer.dataset,
                                  output: trainer.output, python: trainer.python,
                                  simple: false, monitor: trainer)
                    }.disabled(!ready)
                    Button("Rebuild preprocessing") {
                        mlp.start(command: "prepare", dataset: trainer.dataset,
                                  output: trainer.output, python: trainer.python,
                                  simple: false, monitor: trainer, forcePreprocess: true)
                    }.disabled(!ready)
                    if mlp.running {
                        Button("Stop preprocessing") { mlp.stop() }
                    }
                }
                Text("Configure speedometer OCR regions in Record before preprocessing. The resulting .npz and metadata .json files can be uploaded to Colab. Model training takes place in the laboratory notebook.")
                    .foregroundStyle(.secondary)

                if mlp.running {
                    ProgressView(value: mlp.progress)
                    Text(mlp.status)
                }
                if !mlp.previews.isEmpty {
                    GroupBox("YOLO, road and speed visualizations") {
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 185))], spacing: 10) {
                            ForEach(mlp.previews, id: \.self) { path in
                                if let picture = NSImage(contentsOfFile: path) {
                                    Button {
                                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
                                    } label: {
                                        Image(nsImage: picture).resizable().scaledToFit()
                                    }.buttonStyle(.plain)
                                }
                            }
                        }.padding(8)
                    }
                }
                if !mlp.lines.isEmpty {
                    GroupBox("Preprocessing output") {
                        VStack(alignment: .leading, spacing: 4) {
                            ForEach(mlp.lines.indices, id: \.self) { index in
                                Text(mlp.lines[index]).font(.system(.caption, design: .monospaced))
                                    .textSelection(.enabled)
                            }
                        }.padding(8)
                    }
                }
            }.padding(24)
        }
    }
}
