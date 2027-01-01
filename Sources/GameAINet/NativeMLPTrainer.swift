import Foundation

#if canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
import MLX
import MLXNN
import MLXOptimizers
import CoreGraphics
import ImageIO

/// Numerical training core. Dataset preparation and UI integration are separate.
final class NativeMLP: Module {
    let layers: Sequential

    init(input: Int, hidden: [Int], output: Int, dropout: Float) {
        var modules: [UnaryLayer] = []
        var width = input
        for next in hidden {
            modules.append(Linear(width, next))
            modules.append(ReLU())
            modules.append(Dropout(p: dropout))
            width = next
        }
        modules.append(Linear(width, output))
        self.layers = Sequential(layers: modules)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        layers(x)
    }
}

final class NativeMLPTrainer {
    enum Objective: Equatable {
        case multilabel
        case exclusive
    }

    let model: NativeMLP
    let optimizer: NativeCheckpointAdamW
    let objective: Objective

    init(input: Int, hidden: [Int], output: Int, dropout: Float,
         learningRate: Float, objective: Objective) {
        Memory.cacheLimit = 0
        Memory.clearCache()
        self.model = NativeMLP(input: input, hidden: hidden, output: output, dropout: dropout)
        self.optimizer = NativeCheckpointAdamW(learningRate: learningRate)
        self.objective = objective
        eval(model.parameters())
    }

    private func loss(_ model: NativeMLP, _ x: MLXArray, _ y: MLXArray) -> MLXArray {
        let logits = model(x)
        switch objective {
        case .multilabel:
            // Stable BCE with logits; labels have shape [batch, keys].
            return binaryCrossEntropy(logits: logits, targets: y, withLogits: true, reduction: .mean)
        case .exclusive:
            // Integer class indices, including idle if configured.
            return crossEntropy(logits: logits, targets: y, reduction: .mean)
        }
    }

    /// Call serially from the training worker, never from the UI thread.
    func trainBatch(inputs: MLXArray, targets: MLXArray) -> Float {
        model.train()
        let lossAndGrad = valueAndGrad(model: model, loss)
        let (value, gradients) = lossAndGrad(model, inputs, targets)
        optimizer.update(model: model, gradients: gradients)
        eval(model.parameters(), value)
        return value.item(Float.self)
    }

    func validationLoss(inputs: MLXArray, targets: MLXArray) -> Float {
        model.train(false)
        let value = loss(model, inputs, targets)
        eval(value)
        return value.item(Float.self)
    }

    func logits(inputs: MLXArray) -> MLXArray {
        model.train(false)
        let result = model(inputs)
        eval(result)
        return result
    }
}
 
/// Portable, uncompressed interchange exported from the existing preprocessing cache.
/// Training itself does not invoke Python.
struct NativeMLPDataset {
    struct Manifest: Decodable {
        let rows: Int
        let features: Int
        let keys: [Int]
        let groups: [String]
        let explicitValidation: Bool
        let exclusiveTargets: [Int]?
    }

    struct Geometry: Decodable {
        let slots: Int
        let active_classes: [String]
        let road_features: Int
    }
    let geometry: Geometry
    let manifest: Manifest
    let features: [Float]
    let labels: [Float]
    let training: [Int]
    let validation: [Int]

    enum DatasetError: Error {
        case invalidDimensions, invalidValues, emptySplit, invalidBatch
    }

    init(directory: URL) throws {
        let m = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: directory.appendingPathComponent("manifest.json")))
        guard m.rows > 0, m.features > 0, !m.keys.isEmpty,
              m.groups.count == m.rows,
              m.rows <= Int.max / max(m.features, m.keys.count) / 4 else {
            throw DatasetError.invalidDimensions
        }
        func read(_ name: String, count: Int) throws -> [Float] {
            let data = try Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe)
            guard data.count == count * 4 else { throw DatasetError.invalidDimensions }
            let values = data.withUnsafeBytes { bytes in
                (0..<count).map { i in
                    Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)))
                }
            }
            guard values.allSatisfy({ $0.isFinite }) else { throw DatasetError.invalidValues }
            return values
        }
        let x = try read("features.f32", count: m.rows * m.features)
        let y = try read("labels.f32", count: m.rows * m.keys.count)
        guard y.allSatisfy({ $0 == 0 || $0 == 1 }) else { throw DatasetError.invalidValues }
        var groups: [String: [Int]] = [:]
        for (index, group) in m.groups.enumerated() { groups[group, default: []].append(index) }
        var train: [Int] = [], val: [Int] = []
        for group in groups.keys.sorted() {
            let indices = groups[group]!
            if m.explicitValidation {
                let root = group.split(separator: "/").first.map(String.init)
                if root == "val" || root == "validation" { val += indices } else { train += indices }
            } else if indices.count < 4 {
                train += indices
            } else {
                let cut = max(1, min(indices.count - 1, Int(Double(indices.count) * 0.9)))
                train += indices.prefix(cut)
                val += indices.dropFirst(cut)
            }
        }
        guard !train.isEmpty, !val.isEmpty else { throw DatasetError.emptySplit }
        geometry = try JSONDecoder().decode(Geometry.self, from: Data(contentsOf: directory.appendingPathComponent("preprocessing.json")))
        guard geometry.slots > 0, geometry.road_features >= 0,
              geometry.road_features.isMultiple(of: 3),
              geometry.slots <= m.features / (geometry.active_classes.count + 6),
              geometry.road_features <= m.features - geometry.slots * (geometry.active_classes.count + 6) else {
            throw DatasetError.invalidDimensions
        }
        manifest = m
        features = x
        labels = y
        training = train
        validation = val
    }

    /// Match the Python undersampling policy: scarce directional/idle classes
    /// set the cap; optional handbrake examples are retained.
    func balancedTrainingIndices(indices: [Int]? = nil, exclusive: [Int]? = nil) -> [Int] {
        let training = indices ?? self.training
        let keys = manifest.keys.count
        func active(_ i: Int) -> [Int] {
            if let exclusive { return [exclusive[i] == 0 ? keys : exclusive[i] - 1] }
            let a = (0..<keys).filter { labels[i * keys + $0] > 0 }
            return a.isEmpty ? [keys] : a
        }
        var counts = Array(repeating: 0, count: keys + 1)
        for i in training { for k in active(i) { counts[k] += 1 } }
        let candidates = (Array(0..<min(4, keys)) + [keys]).map { counts[$0] }.filter { $0 > 0 }
        guard let cap = candidates.min() else { return training.shuffled() }
        let order = training.shuffled().map { i in
            (i, active(i).map { counts[$0] }.min() ?? 0)
        }.sorted { $0.1 < $1.1 }
        var used = Array(repeating: 0, count: keys + 1)
        var selected: [Int] = []
        for (i, _) in order {
            let a = active(i)
            if a.allSatisfy({ used[$0] < cap }) || (keys > 4 && a.contains(4)) {
                selected.append(i)
                for k in a { used[k] += 1 }
            }
        }
        return selected.shuffled()
    }

    func batch(_ indices: ArraySlice<Int>, flipProbability: Double = 0, flipKeys: (Int, Int)? = nil) -> (MLXArray, MLXArray) {
        let width = manifest.features, keys = manifest.keys.count
        var x: [Float] = [], y: [Float] = []
        x.reserveCapacity(indices.count * width)
        y.reserveCapacity(indices.count * keys)
        for i in indices {
            x.append(contentsOf: features[(i * width)..<((i + 1) * width)])
            y.append(contentsOf: labels[(i * keys)..<((i + 1) * keys)])
            if let (left, right) = flipKeys, Double.random(in: 0..<1) < flipProbability {
                let base = x.count - width
                let classes = geometry.active_classes.count
                let slotWidth = classes + 6
                for slot in 0..<geometry.slots {
                    let center = base + slot * slotWidth + classes
                    if x[center + 5] > 0 { x[center] = 1 - x[center] }
                }
                let roadStart = base + geometry.slots * slotWidth
                for offset in stride(from: 0, to: geometry.road_features, by: 3) {
                    let j = roadStart + offset
                    if x[j + 2] > 0 {
                        let oldLeft = x[j]
                        x[j] = 1 - x[j + 1]
                        x[j + 1] = 1 - oldLeft
                    }
                }
                y.swapAt(y.count - keys + left, y.count - keys + right)
            }
        }
        return (MLXArray(x, [indices.count, width]), MLXArray(y, [indices.count, keys]))
    }
}

extension NativeMLPTrainer {
    struct EpochResult {
        let epoch: Int
        let trainingLoss: Float
        let validationLoss: Float
        let thresholds: [Float]
        let recordedCounts: [Int]
        let predictedCounts: [Int]
    }

    /// Initial multilabel epoch runner. Exclusive targets require timestamp-based
    /// conflict resolution and are deliberately not silently approximated.
    func runMultilabel(dataset: NativeMLPDataset, epochs: Int, batchSize: Int,
                       flipProbability: Double = 0, flipLeft: Int? = nil, flipRight: Int? = nil,
                       checkpointDirectory: URL? = nil,
                      startingEpoch: Int = 0, previousBest: Float = .infinity,
                       cancelled: () -> Bool,
                       onEpoch: (EpochResult) -> Void) throws {
        guard case .multilabel = objective, epochs > 0, startingEpoch >= 0, startingEpoch <= Int.max - epochs, batchSize > 0 else {
            throw NativeMLPDataset.DatasetError.invalidBatch
        }
        guard (0...1).contains(flipProbability) else { throw NativeMLPDataset.DatasetError.invalidBatch }
        var flipKeys: (Int, Int)?
        if flipProbability > 0 {
            guard let left = flipLeft, let right = flipRight, left != right,
                  let l = dataset.manifest.keys.firstIndex(of: left),
                  let r = dataset.manifest.keys.firstIndex(of: right) else {
                throw NativeMLPDataset.DatasetError.invalidBatch
            }
            flipKeys = (l, r)
        }
        var best = previousBest
        for epoch in (startingEpoch + 1)...(startingEpoch + epochs) {
            if cancelled() { return }
            let indices = dataset.balancedTrainingIndices()
            var trainSum: Double = 0, valSum: Double = 0
            for start in stride(from: 0, to: indices.count, by: batchSize) {
                if cancelled() { return }
                let batch = indices[start..<min(start + batchSize, indices.count)]
                let (x, y) = dataset.batch(batch, flipProbability: flipProbability, flipKeys: flipKeys)
                trainSum += Double(trainBatch(inputs: x, targets: y)) * Double(batch.count)
            }
            let validation = dataset.validation
            var probabilities: [Float] = []
            var targets: [Float] = []
            for start in stride(from: 0, to: validation.count, by: batchSize) {
                if cancelled() { return }
                let batch = validation[start..<min(start + batchSize, validation.count)]
                let (x, y) = dataset.batch(batch)
                valSum += Double(validationLoss(inputs: x, targets: y)) * Double(batch.count)
                probabilities += sigmoid(logits(inputs: x)).asArray(Float.self)
                targets += y.asArray(Float.self)
            }
            let trainLoss = Float(trainSum / Double(indices.count))
            let valLoss = Float(valSum / Double(validation.count))
            guard trainLoss.isFinite, valLoss.isFinite else { throw NativeMLPDataset.DatasetError.invalidValues }
            let keys = dataset.manifest.keys.count
            let thresholds = Self.calibrate(probabilities: probabilities, targets: targets, keys: keys)
            var recorded = Array(repeating: 0, count: keys)
            var predicted = recorded
            for i in targets.indices {
                let k = i % keys
                if targets[i] > 0 { recorded[k] += 1 }
                if probabilities[i] >= thresholds[k] { predicted[k] += 1 }
            }
            if let directory = checkpointDirectory {
                try saveWeights(to: directory.appendingPathComponent("latest.safetensors"), epoch: epoch, validationLoss: valLoss, thresholds: thresholds, dataset: dataset)
                if valLoss < best {
                    try saveWeights(to: directory.appendingPathComponent("best.safetensors"), epoch: epoch, validationLoss: valLoss, thresholds: thresholds, dataset: dataset)
                    best = valLoss
                }
            }
            onEpoch(EpochResult(epoch: epoch, trainingLoss: trainLoss, validationLoss: valLoss, thresholds: thresholds, recordedCounts: recorded, predictedCounts: predicted))
        }
    }
}
 
extension NativeMLPTrainer {
    /// Exact per-key F1 maximization, evaluating tied scores together.
    static func calibrate(probabilities: [Float], targets: [Float], keys: Int) -> [Float] {
        precondition(keys > 0 && probabilities.count == targets.count && targets.count.isMultiple(of: keys))
        let rows = targets.count / keys
        return (0..<keys).map { key in
            let positives = (0..<rows).reduce(0) { $0 + (targets[$1 * keys + key] > 0 ? 1 : 0) }
            guard positives > 0 else { return 1.000001 }
            let order = (0..<rows).sorted { probabilities[$0 * keys + key] > probabilities[$1 * keys + key] }
            var tp = 0, best: Float = -1, threshold: Float = 0.5
            for (position, row) in order.enumerated() {
                let score = probabilities[row * keys + key]
                if targets[row * keys + key] > 0 { tp += 1 }
                if position + 1 < rows && probabilities[order[position + 1] * keys + key] == score { continue }
                let f1 = 2 * Float(tp) / Float(position + 1 + positives)
                if f1 > best { best = f1; threshold = score }
            }
            return threshold
        }
    }

    /// Model and named optimizer moments at an epoch boundary.
    func saveWeights(to url: URL, epoch: Int, validationLoss: Float, thresholds: [Float] = [], dataset: NativeMLPDataset? = nil, includeIdle: Bool = false) throws {
        let directory = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let temporary = directory.appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: temporary) }
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for (key, value) in optimizer.first { arrays["__optimizer__.first." + key] = value }
        for (key, value) in optimizer.second { arrays["__optimizer__.second." + key] = value }
        var metadata: [String: String] = [
            "backend": "mlx-swift", "mode": "mlp", "epoch": String(epoch),
            "validationLoss": String(validationLoss), "optimizerIncluded": "true", "optimizer": "native-adamw-uncorrected-v1",
            "learningRate": String(optimizer.learningRate), "objective": objective == .exclusive ? "exclusive" : "multilabel", "thresholds": thresholds.map { String($0) }.joined(separator: ",")
        ]
        if let dataset {
            metadata["keys"] = dataset.manifest.keys.map(String.init).joined(separator: ",")
            metadata["features"] = String(dataset.manifest.features)
            metadata["slots"] = String(dataset.geometry.slots)
            metadata["classes"] = String(data: try JSONEncoder().encode(dataset.geometry.active_classes), encoding: .utf8)
            metadata["roadFeatures"] = String(dataset.geometry.road_features)
            metadata["includeIdle"] = String(includeIdle)
        }
        try MLX.save(arrays: arrays, metadata: metadata, url: temporary)
        if FileManager.default.fileExists(atPath: url.path) {
            _ = try FileManager.default.replaceItemAt(url, withItemAt: temporary)
        } else {
            try FileManager.default.moveItem(at: temporary, to: url)
        }
    }

    func resumeCheckpoint(from url: URL, dataset: NativeMLPDataset, includeIdle: Bool = false) throws -> Int {
        let metadata = try NativeVisionBaselineTrainer.checkpointMetadata(at: url)
        let classes = String(data: try JSONEncoder().encode(dataset.geometry.active_classes), encoding: .utf8)
        let required = [
            "backend": "mlx-swift", "mode": "mlp", "optimizerIncluded": "true",
            "optimizer": "native-adamw-uncorrected-v1",
            "objective": objective == .exclusive ? "exclusive" : "multilabel",
            "keys": dataset.manifest.keys.map(String.init).joined(separator: ","),
            "features": String(dataset.manifest.features), "slots": String(dataset.geometry.slots),
            "classes": classes ?? "", "roadFeatures": String(dataset.geometry.road_features),
            "includeIdle": String(includeIdle)
        ]
        for (key, value) in required where metadata[key] != value {
            throw NativeVisionBaselineTrainer.CheckpointError.incompatibleMetadata(key)
        }
        guard let raw = metadata["epoch"], let epoch = Int(raw), epoch > 0 else {
            throw NativeVisionBaselineTrainer.CheckpointError.incompatibleMetadata("epoch")
        }
        let arrays = try MLX.loadArrays(url: url)
        func moments(_ prefix: String) -> [String: MLXArray] {
            Dictionary(uniqueKeysWithValues: arrays.filter { $0.key.hasPrefix(prefix) }
                .map { (String($0.key.dropFirst(prefix.count)), $0.value) })
        }
        try loadWeights(from: url)
        try optimizer.restore(first: moments("__optimizer__.first."), second: moments("__optimizer__.second."), model: model)
        return epoch
    }

    func loadWeights(from url: URL) throws {
        let arrays = try MLX.loadArrays(url: url).filter { !$0.key.hasPrefix("__optimizer__.") }
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        guard Set(arrays.keys) == Set(expected.keys),
              arrays.allSatisfy({ expected[$0.key]?.shape == $0.value.shape }) else {
            throw NativeMLPDataset.DatasetError.invalidDimensions
        }
        model.update(parameters: ModuleParameters.unflattened(arrays.map { ($0.key, $0.value) }))
        eval(model.parameters())
    }
}
 
extension NativeMLPTrainer {
    /// Exclusive labels are resolved from original event timestamps by the cache
    /// exporter. A negative target means ambiguous and must be excluded.
    func runExclusive(dataset: NativeMLPDataset, epochs: Int, batchSize: Int,
                      includeIdle: Bool, checkpointDirectory: URL? = nil,
                      startingEpoch: Int = 0, previousBest: Float = .infinity,
                      cancelled: () -> Bool, onEpoch: (EpochResult) -> Void) throws {
        guard case .exclusive = objective, epochs > 0, startingEpoch >= 0, startingEpoch <= Int.max - epochs, batchSize > 0,
              let targets = dataset.manifest.exclusiveTargets,
              targets.count == dataset.manifest.rows,
              targets.allSatisfy({ (-1...dataset.manifest.keys.count).contains($0) }) else {
            throw NativeMLPDataset.DatasetError.invalidBatch
        }
        let keys = dataset.manifest.keys.count
        let offset = includeIdle ? 0 : 1
        let train = dataset.training.filter { targets[$0] >= offset }
        let val = dataset.validation.filter { targets[$0] >= offset }
        guard !train.isEmpty, !val.isEmpty else { throw NativeMLPDataset.DatasetError.emptySplit }
        var best = previousBest
        for epoch in (startingEpoch + 1)...(startingEpoch + epochs) {
            if cancelled() { return }
            let indices = dataset.balancedTrainingIndices(indices: train, exclusive: targets)
            guard !indices.isEmpty else { throw NativeMLPDataset.DatasetError.emptySplit }
            var trainSum: Double = 0, valSum: Double = 0
            var recorded = Array(repeating: 0, count: keys)
            var predicted = recorded
            for start in stride(from: 0, to: indices.count, by: batchSize) {
                if cancelled() { return }
                let batch = indices[start..<min(start + batchSize, indices.count)]
                let (x, _) = dataset.batch(batch)
                let y = MLXArray(batch.map { Int32(targets[$0] - offset) })
                trainSum += Double(trainBatch(inputs: x, targets: y)) * Double(batch.count)
            }
            for start in stride(from: 0, to: val.count, by: batchSize) {
                if cancelled() { return }
                let batch = val[start..<min(start + batchSize, val.count)]
                let (x, _) = dataset.batch(batch)
                let y = MLXArray(batch.map { Int32(targets[$0] - offset) })
                valSum += Double(validationLoss(inputs: x, targets: y)) * Double(batch.count)
                let classes = argMax(logits(inputs: x), axis: -1).asArray(Int32.self)
                for (row, prediction) in zip(batch, classes) {
                    let actual = targets[row] - 1
                    let chosen = Int(prediction) + offset - 1
                    if actual >= 0 { recorded[actual] += 1 }
                    if chosen >= 0 && chosen < keys { predicted[chosen] += 1 }
                }
            }
            let trainLoss = Float(trainSum / Double(indices.count))
            let valLoss = Float(valSum / Double(val.count))
            guard trainLoss.isFinite, valLoss.isFinite else { throw NativeMLPDataset.DatasetError.invalidValues }
            if let directory = checkpointDirectory {
                try saveWeights(to: directory.appendingPathComponent("latest.safetensors"), epoch: epoch, validationLoss: valLoss, dataset: dataset, includeIdle: includeIdle)
                if valLoss < best {
                    try saveWeights(to: directory.appendingPathComponent("best.safetensors"), epoch: epoch, validationLoss: valLoss, dataset: dataset, includeIdle: includeIdle)
                    best = valLoss
                }
            }
            onEpoch(EpochResult(epoch: epoch, trainingLoss: trainLoss, validationLoss: valLoss,
                                thresholds: [], recordedCounts: recorded, predictedCounts: predicted))
        }
    }
}

/// Native image classifier baseline, using NHWC tensors as required by MLX.
/// This is deliberately not labelled as a torchvision-compatible backbone.
/// Basic residual block for the native ResNet-18/34 family.
final class NativeResidualBlock: Module, UnaryLayer {
    let conv1: Conv2d
    let conv2: Conv2d
    let bn1: BatchNorm
    let bn2: BatchNorm
    let projection: Sequential?

    init(input: Int, output: Int, stride: Int) {
        conv1 = Conv2d(inputChannels: input, outputChannels: output, kernelSize: 3, stride: IntOrPair(stride), padding: 1, bias: false)
        conv2 = Conv2d(inputChannels: output, outputChannels: output, kernelSize: 3, padding: 1, bias: false)
        bn1 = BatchNorm(featureCount: output)
        bn2 = BatchNorm(featureCount: output)
        projection = input != output || stride != 1 ? Sequential(layers: [
            Conv2d(inputChannels: input, outputChannels: output, kernelSize: 1, stride: IntOrPair(stride), bias: false),
            BatchNorm(featureCount: output)
        ]) : nil
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        relu(bn2(conv2(relu(bn1(conv1(x))))) + (projection?(x) ?? x))
    }
}

/// ResNet bottleneck, with the torchvision v1.5 stride in the 3x3 convolution.
final class NativeResidualBottleneck: Module, UnaryLayer {
    let conv1: Conv2d
    let conv2: Conv2d
    let conv3: Conv2d
    let bn1: BatchNorm
    let bn2: BatchNorm
    let bn3: BatchNorm
    let projection: Sequential?

    init(input: Int, width: Int, stride: Int) {
        let output = width * 4
        conv1 = Conv2d(inputChannels: input, outputChannels: width, kernelSize: 1, bias: false)
        conv2 = Conv2d(inputChannels: width, outputChannels: width, kernelSize: 3, stride: IntOrPair(stride), padding: 1, bias: false)
        conv3 = Conv2d(inputChannels: width, outputChannels: output, kernelSize: 1, bias: false)
        bn1 = BatchNorm(featureCount: width)
        bn2 = BatchNorm(featureCount: width)
        bn3 = BatchNorm(featureCount: output)
        projection = input != output || stride != 1 ? Sequential(layers: [
            Conv2d(inputChannels: input, outputChannels: output, kernelSize: 1, stride: IntOrPair(stride), bias: false),
            BatchNorm(featureCount: output)
        ]) : nil
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = relu(bn1(conv1(x)))
        let z = relu(bn2(conv2(y)))
        return relu(bn3(conv3(z)) + (projection?(x) ?? x))
    }
}

/// MobileNetV3 inverted residual with optional squeeze-and-excitation.
final class NativeMobileBlock: Module, UnaryLayer {
    let expansion: Sequential?
    let depthwise: Sequential
    let squeeze: Conv2d?
    let excite: Conv2d?
    let project: Sequential
    let residual: Bool
    let hard: Bool

    init(input: Int, expanded: Int, output: Int, kernel: Int, stride: Int, se: Bool, hard: Bool) {
        self.hard = hard
        residual = stride == 1 && input == output
        expansion = input == expanded ? nil : Sequential(layers: [
            Conv2d(inputChannels: input, outputChannels: expanded, kernelSize: 1, bias: false),
            BatchNorm(featureCount: expanded)
        ])
        depthwise = Sequential(layers: [
            Conv2d(inputChannels: expanded, outputChannels: expanded, kernelSize: IntOrPair(kernel), stride: IntOrPair(stride), padding: IntOrPair(kernel / 2), groups: expanded, bias: false),
            BatchNorm(featureCount: expanded)
        ])
        let reduced = max(8, Int((Double(expanded) / 4 / 8).rounded()) * 8)
        squeeze = se ? Conv2d(inputChannels: expanded, outputChannels: reduced, kernelSize: 1) : nil
        excite = se ? Conv2d(inputChannels: reduced, outputChannels: expanded, kernelSize: 1) : nil
        project = Sequential(layers: [
            Conv2d(inputChannels: expanded, outputChannels: output, kernelSize: 1, bias: false),
            BatchNorm(featureCount: output)
        ])
    }

    private func activate(_ x: MLXArray) -> MLXArray {
        hard ? x * clip(x + 3, min: 0, max: 6) / 6 : relu(x)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = expansion.map { activate($0(x)) } ?? x
        y = activate(depthwise(y))
        if let squeeze, let excite {
            let pooled = mean(y, axes: [1, 2], keepDims: true)
            y = y * (clip(excite(relu(squeeze(pooled))) + 3, min: 0, max: 6) / 6)
        }
        y = project(y)
        return residual ? x + y : y
    }
}

final class NativeHardSwish: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray { x * clip(x + 3, min: 0, max: 6) / 6 }
}

/// EfficientNet MBConv with SiLU and squeeze-excitation.
final class NativeEfficientBlock: Module, UnaryLayer {
    let expansion: Sequential?
    let depthwise: Sequential
    let squeeze: Conv2d
    let excite: Conv2d
    let project: Sequential
    let residual: Bool

    init(input: Int, output: Int, ratio: Int, kernel: Int, stride: Int) {
        let expanded = input * ratio
        residual = stride == 1 && input == output
        expansion = ratio == 1 ? nil : Sequential(layers: [
            Conv2d(inputChannels: input, outputChannels: expanded, kernelSize: 1, bias: false),
            BatchNorm(featureCount: expanded)
        ])
        depthwise = Sequential(layers: [
            Conv2d(inputChannels: expanded, outputChannels: expanded, kernelSize: IntOrPair(kernel), stride: IntOrPair(stride), padding: IntOrPair(kernel / 2), groups: expanded, bias: false),
            BatchNorm(featureCount: expanded)
        ])
        let reduced = max(1, input / 4)
        squeeze = Conv2d(inputChannels: expanded, outputChannels: reduced, kernelSize: 1)
        excite = Conv2d(inputChannels: reduced, outputChannels: expanded, kernelSize: 1)
        project = Sequential(layers: [
            Conv2d(inputChannels: expanded, outputChannels: output, kernelSize: 1, bias: false),
            BatchNorm(featureCount: output)
        ])
    }

    private func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = expansion.map { silu($0(x)) } ?? x
        y = silu(depthwise(y))
        y = y * sigmoid(excite(silu(squeeze(mean(y, axes: [1, 2], keepDims: true)))))
        y = project(y)
        return residual ? x + y : y
    }
}

final class NativeSiLU: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }
}

final class NativeVisionBaseline: Module {
    let features: Sequential
    let classifier: Linear

    init(output: Int, backbone: String = "native-baseline-v1") {
        if ["efficientnet", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4"].contains(backbone) {
            let scales: [String: (Double, Double)] = [
                "efficientnet": (1.0, 1.0), "efficientnet_b2": (1.1, 1.2),
                "efficientnet_b3": (1.2, 1.4), "efficientnet_b4": (1.4, 1.8)
            ]
            let (widthScale, depthScale) = scales[backbone]!
            func width(_ n: Int) -> Int {
                let scaled = Double(n) * widthScale
                let rounded = max(8, Int(scaled + 4) / 8 * 8)
                return Double(rounded) < 0.9 * scaled ? rounded + 8 : rounded
            }
            // expansion ratio, kernel, stride, output width, repeats
            let specs = [(1,3,1,16,1), (6,3,2,24,2), (6,5,2,40,2),
                         (6,3,2,80,3), (6,5,1,112,3), (6,5,2,192,4), (6,3,1,320,1)]
            var input = width(32)
            var layers: [UnaryLayer] = [
                Conv2d(inputChannels: 3, outputChannels: input, kernelSize: 3, stride: 2, padding: 1, bias: false),
                BatchNorm(featureCount: input), NativeSiLU()
            ]
            for (ratio, kernel, stride, channels, repeats) in specs {
                let outputWidth = width(channels)
                for block in 0..<Int(ceil(Double(repeats) * depthScale)) {
                    layers.append(NativeEfficientBlock(input: input, output: outputWidth, ratio: ratio, kernel: kernel,
                        stride: block == 0 ? stride : 1))
                    input = outputWidth
                }
            }
            let finalWidth = input * 4
            layers.append(Conv2d(inputChannels: input, outputChannels: finalWidth, kernelSize: 1, bias: false))
            layers.append(BatchNorm(featureCount: finalWidth))
            layers.append(NativeSiLU())
            features = Sequential(layers: layers)
            classifier = Linear(finalWidth, output)
            return
        }
        if backbone == "mobilenet" || backbone == "mobilenet_large" {
            let small = backbone == "mobilenet"
            // kernel, expansion, output, stride, squeeze-excitation, hard-swish
            let specs: [(Int, Int, Int, Int, Bool, Bool)] = small ? [
                (3,16,16,2,true,false), (3,72,24,2,false,false), (3,88,24,1,false,false),
                (5,96,40,2,true,true), (5,240,40,1,true,true), (5,240,40,1,true,true),
                (5,120,48,1,true,true), (5,144,48,1,true,true),
                (5,288,96,2,true,true), (5,576,96,1,true,true), (5,576,96,1,true,true)
            ] : [
                (3,16,16,1,false,false), (3,64,24,2,false,false), (3,72,24,1,false,false),
                (5,72,40,2,true,false), (5,120,40,1,true,false), (5,120,40,1,true,false),
                (3,240,80,2,false,true), (3,200,80,1,false,true), (3,184,80,1,false,true),
                (3,184,80,1,false,true), (3,480,112,1,true,true), (3,672,112,1,true,true),
                (5,672,160,2,true,true), (5,960,160,1,true,true), (5,960,160,1,true,true)
            ]
            var layers: [UnaryLayer] = [
                Conv2d(inputChannels: 3, outputChannels: 16, kernelSize: 3, stride: 2, padding: 1, bias: false),
                BatchNorm(featureCount: 16), NativeHardSwish()
            ]
            var input = 16
            for (kernel, expanded, width, stride, se, hard) in specs {
                layers.append(NativeMobileBlock(input: input, expanded: expanded, output: width, kernel: kernel, stride: stride, se: se, hard: hard))
                input = width
            }
            let finalWidth = small ? 576 : 960
            layers.append(Conv2d(inputChannels: input, outputChannels: finalWidth, kernelSize: 1, bias: false))
            layers.append(BatchNorm(featureCount: finalWidth))
            layers.append(NativeHardSwish())
            features = Sequential(layers: layers)
            classifier = Linear(finalWidth, output)
            return
        }
        if ["resnet18", "resnet34", "resnet50", "resnet101"].contains(backbone) {
            var layers: [UnaryLayer] = [Conv2d(inputChannels: 3, outputChannels: 64, kernelSize: 7, stride: 2, padding: 3, bias: false), BatchNorm(featureCount: 64), ReLU(), MaxPool2d(kernelSize: 3, stride: 2, padding: 1)]
            let depths = backbone == "resnet18" ? [2, 2, 2, 2] : (backbone == "resnet101" ? [3, 4, 23, 3] : [3, 4, 6, 3])
            let bottleneck = backbone == "resnet50" || backbone == "resnet101"
            var input = 64
            for (stage, depth) in depths.enumerated() {
                let width = 64 << stage
                for block in 0..<depth {
                    let stride = stage > 0 && block == 0 ? 2 : 1
                    if bottleneck {
                        layers.append(NativeResidualBottleneck(input: input, width: width, stride: stride))
                        input = width * 4
                    } else {
                        layers.append(NativeResidualBlock(input: input, output: width, stride: stride))
                        input = width
                    }
                }
            }
            features = Sequential(layers: layers)
            classifier = Linear(input, output)
            return
        }
        features = Sequential(layers: [
            Conv2d(inputChannels: 3, outputChannels: 32, kernelSize: 3, stride: 2, padding: 1),
            ReLU(),
            Conv2d(inputChannels: 32, outputChannels: 64, kernelSize: 3, stride: 2, padding: 1),
            ReLU(),
            Conv2d(inputChannels: 64, outputChannels: 128, kernelSize: 3, stride: 2, padding: 1),
            ReLU(),
            Conv2d(inputChannels: 128, outputChannels: 256, kernelSize: 3, stride: 2, padding: 1),
            ReLU()
        ])
        classifier = Linear(256, output)
    }

    func callAsFunction(_ images: MLXArray) -> MLXArray {
        classifier(mean(features(images), axes: [1, 2]))
    }
}

/// AdamW with named moment tensors, using the same uncorrected moment
/// equations as MLX Swift 0.31.3. Unlike the library's internal state tree,
/// these tensors can be serialized and restored by the application.
final class NativeCheckpointAdamW {
    let learningRate: Float
    private(set) var first: [String: MLXArray] = [:]
    private(set) var second: [String: MLXArray] = [:]

    init(learningRate: Float) { self.learningRate = learningRate }

    func update(model: Module, gradients: ModuleParameters) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var updated: [(String, MLXArray)] = []
        for (key, gradient) in gradients.flattened() {
            guard let parameter = parameters[key] else { preconditionFailure("Unknown gradient parameter: \(key)") }
            let m = 0.9 * (first[key] ?? MLXArray.zeros(like: parameter)) + 0.1 * gradient
            let v = 0.999 * (second[key] ?? MLXArray.zeros(like: parameter)) + 0.001 * square(gradient)
            first[key] = m
            second[key] = v
            updated.append((key, parameter * (1 - learningRate * 0.01) - learningRate * m / (sqrt(v) + 1e-8)))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
        eval(Array(first.values) + Array(second.values))
    }

    func restore(first: [String: MLXArray], second: [String: MLXArray], model: Module) throws {
        let expected = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        guard Set(first.keys) == Set(expected.keys), Set(second.keys) == Set(expected.keys),
              first.allSatisfy({ expected[$0.key]?.shape == $0.value.shape }),
              second.allSatisfy({ expected[$0.key]?.shape == $0.value.shape }) else {
            throw NativeMLPDataset.DatasetError.invalidDimensions
        }
        self.first = first
        self.second = second
        eval(Array(first.values) + Array(second.values))
    }
}

final class NativeVisionBaselineTrainer {
    let model: NativeVisionBaseline
    let optimizer: NativeCheckpointAdamW
    let exclusive: Bool
    let backbone: String

    init(output: Int, learningRate: Float, exclusive: Bool, backbone: String = "native-baseline-v1") {
        Memory.cacheLimit = 0
        Memory.clearCache()
        self.backbone = backbone
        model = NativeVisionBaseline(output: output, backbone: backbone)
        optimizer = NativeCheckpointAdamW(learningRate: learningRate)
        self.exclusive = exclusive
        eval(model.parameters())
    }

    private func loss(_ model: NativeVisionBaseline, _ images: MLXArray, _ targets: MLXArray) -> MLXArray {
        let logits = model(images)
        if exclusive {
            return crossEntropy(logits: logits, targets: targets, reduction: .mean)
        }
        return binaryCrossEntropy(logits: logits, targets: targets, withLogits: true, reduction: .mean)
    }

    func trainBatch(images: MLXArray, targets: MLXArray) -> Float {
        model.train()
        let (value, gradients) = valueAndGrad(model: model, loss)(model, images, targets)
        optimizer.update(model: model, gradients: gradients)
        eval(model.parameters(), value)
        return value.item(Float.self)
    }

    func validateBatch(images: MLXArray, targets: MLXArray) -> Float {
        model.train(false)
        let value = loss(model, images, targets)
        eval(value)
        return value.item(Float.self)
    }
}

/// Bounded cache of resized RGB bytes, shared by training batches.
/// Random transforms are applied after lookup, never persisted in the cache.
struct NativeVisionAugmentation: Sendable {
    var brightness: Double = 0
    var contrast: Double = 0
    var saturation: Double = 0
    var sharpness: Double = 0
    var hue: Double = 0

    func apply(_ pixels: inout [Float], side: Int) {
        func factor(_ amount: Double) -> Float {
            let a = max(0, min(1, amount))
            return Float.random(in: Float(1-a)...Float(1+a))
        }
        func clamp(_ x: Float) -> Float { min(1, max(0, x)) }
        let operations = [0, 1, 2, 3].shuffled()
        for operation in operations {
            switch operation {
            case 0 where brightness > 0:
                let f = factor(brightness)
                for i in pixels.indices { pixels[i] = clamp(pixels[i] * f) }
            case 1 where contrast > 0:
                let f = factor(contrast)
                var average: Float = 0
                for i in stride(from: 0, to: pixels.count, by: 3) {
                    average += 0.299*pixels[i] + 0.587*pixels[i+1] + 0.114*pixels[i+2]
                }
                average /= Float(pixels.count / 3)
                for i in pixels.indices { pixels[i] = clamp(average + f * (pixels[i]-average)) }
            case 2 where saturation > 0:
                let f = factor(saturation)
                for i in stride(from: 0, to: pixels.count, by: 3) {
                    let gray = 0.299*pixels[i] + 0.587*pixels[i+1] + 0.114*pixels[i+2]
                    for c in 0..<3 { pixels[i+c] = clamp(gray + f*(pixels[i+c]-gray)) }
                }
            case 3 where hue > 0:
                let h = Float.random(in: -Float(min(0.5,hue))...Float(min(0.5,hue)))
                for i in stride(from: 0, to: pixels.count, by: 3) {
                    let r = pixels[i], g = pixels[i+1], b = pixels[i+2]
                    let hi = max(r,g,b), lo = min(r,g,b), d = hi-lo
                    if d == 0 { continue }
                    var angle: Float
                    if hi == r { angle = (g-b)/d }
                    else if hi == g { angle = (b-r)/d+2 }
                    else { angle = (r-g)/d+4 }
                    angle = angle/6+h
                    angle -= floor(angle)
                    let sector = angle*6, k = Int(sector), f = sector-Float(k)
                    let p = lo, q = hi-d*f, t = lo+d*f
                    let rgb: (Float,Float,Float)
                    switch k { case 0: rgb=(hi,t,p); case 1: rgb=(q,hi,p); case 2: rgb=(p,hi,t); case 3: rgb=(p,q,hi); case 4: rgb=(t,p,hi); default: rgb=(hi,p,q) }
                    pixels[i]=rgb.0; pixels[i+1]=rgb.1; pixels[i+2]=rgb.2
                }
            default: break
            }
        }
        if sharpness > 0 && side > 2 {
            let f = Float.random(in: 1...Float(1+min(4,sharpness)))
            let source = pixels
            for y in 1..<(side-1) {
                for x in 1..<(side-1) {
                    for c in 0..<3 {
                        let i = (y*side+x)*3+c
                        var sum = source[i]*5
                        for dy in -1...1 {
                            for dx in -1...1 where dx != 0 || dy != 0 {
                                sum += source[((y+dy)*side+x+dx)*3+c]
                            }
                        }
                        let blurred = sum/13
                        pixels[i] = clamp(blurred+f*(source[i]-blurred))
                    }
                }
            }
        }
    }
}

final class NativeVisionImageCache: @unchecked Sendable {
    enum ImageError: Error { case unreadable(URL), invalidSize, invalidBatch }
    let side: Int
    private let limit: Int
    private var used = 0
    private var images: [URL: [UInt8]] = [:]
    private let lock = NSLock()

    init(side: Int = 224, budgetBytes: Int = 0) {
        self.side = max(1, min(side, 4096))
        self.limit = max(0, budgetBytes)
    }

    func rgb(_ url: URL) throws -> [UInt8] {
        lock.lock()
        let cached = images[url]
        lock.unlock()
        if let cached { return cached }
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw ImageError.unreadable(url)
        }
        var rgba = [UInt8](repeating: 0, count: side * side * 4)
        let rendered = rgba.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(data: bytes.baseAddress, width: side, height: side,
                bitsPerComponent: 8, bytesPerRow: side * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue) else { return false }
            context.interpolationQuality = .medium
            context.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
            return true
        }
        guard rendered else { throw ImageError.unreadable(url) }
        var result = [UInt8]()
        result.reserveCapacity(side * side * 3)
        for i in stride(from: 0, to: rgba.count, by: 4) {
            result.append(contentsOf: rgba[i..<(i + 3)])
        }
        lock.lock()
        defer { lock.unlock() }
        let cost = result.count + 256
        if images[url] == nil && cost <= limit - used {
            images[url] = result
            used += cost
        }
        return result
    }

    /// Decode and transform on CPU in bounded parallel chunks. MLX arrays
    /// are constructed only on the training thread, in original sample order.
    func pixels(urls: [URL], flips: [Bool], normalize: Bool, workers: Int = 4, augmentation: NativeVisionAugmentation = .init()) throws -> [Float] {
        guard !urls.isEmpty, urls.count == flips.count else { throw ImageError.invalidBatch }
        let means: [Float] = [0.485, 0.456, 0.406]
        let deviations: [Float] = [0.229, 0.224, 0.225]
        let count = side * side * 3
        var values: [Float] = []
        values.reserveCapacity(urls.count * count)
        let parallelism = max(1, min(workers, 16))
        for start in stride(from: 0, to: urls.count, by: parallelism) {
            let length = min(parallelism, urls.count - start)
            let results = NativeVisionDecodeResults(count: length)
            DispatchQueue.concurrentPerform(iterations: length) { offset in
                let index = start + offset
                results.store(offset, Result {
                    let bytes = try self.rgb(urls[index])
                    var pixels = [Float](repeating: 0, count: count)
                    for y in 0..<self.side {
                        for x in 0..<self.side {
                            let source = (y * self.side + (flips[index] ? self.side - 1 - x : x)) * 3
                            let target = (y * self.side + x) * 3
                            for c in 0..<3 {
                                let value = Float(bytes[source + c]) / 255
                                pixels[target + c] = value
                            }
                        }
                    }
                    augmentation.apply(&pixels, side: self.side)
                    if normalize {
                        for i in pixels.indices { pixels[i] = (pixels[i] - means[i % 3]) / deviations[i % 3] }
                    }
                    return pixels
                })
            }
            for result in results.ordered() { values.append(contentsOf: try result.get()) }
        }
        return values
    }

}

/// Lock-protected result slots for concurrent CPU decoding.
private final class NativeVisionDecodeResults: @unchecked Sendable {
    private let lock = NSLock()
    private var slots: [Result<[Float], Error>?]
    init(count: Int) { slots = Array(repeating: nil, count: count) }
    func store(_ index: Int, _ result: Result<[Float], Error>) {
        lock.lock(); defer { lock.unlock() }
        slots[index] = result
    }
    func ordered() -> [Result<[Float], Error>] {
        lock.lock(); defer { lock.unlock() }
        return slots.map { $0 ?? .failure(NativeVisionImageCache.ImageError.invalidBatch) }
    }
}

/// Recording reader shared by native image training on Apple platforms.
struct NativeVisionDataset: Sendable {
    struct Sample: Sendable {
        let image: URL
        let keys: Set<Int>
        let recent: [Int: Int]
    }
    let keys: [Int]
    let training: [Sample]
    let validation: [Sample]
    enum DatasetError: Error { case malformedCSV(URL), invalidRecording(URL), emptySplit, emptyVocabulary }

    // RFC 4180 quoting, escaped quotes, CRLF and embedded newlines.
    static func csv(_ url: URL) throws -> [[String: String]] {
        let source = try String(contentsOf: url, encoding: .utf8)
        var records: [[String]] = [], row: [String] = [], field = ""
        var quoted = false
        let chars = Array(source)
        var i = 0
        while i < chars.count {
            let c = chars[i]
            if c == "\"" {
                if quoted && i + 1 < chars.count && chars[i + 1] == "\"" {
                    field.append(c); i += 1
                } else { quoted.toggle() }
            } else if !quoted && c == "," {
                row.append(field); field = ""
            } else if !quoted && (c == "\n" || c == "\r" || c == "\r\n") {
                row.append(field); field = ""
                if row.contains(where: { !$0.isEmpty }) { records.append(row) }
                row = []
            } else { field.append(c) }
            i += 1
        }
        guard !quoted else { throw DatasetError.malformedCSV(url) }
        if !row.isEmpty || !field.isEmpty { row.append(field); records.append(row) }
        guard var header = records.first, !header.isEmpty else { return [] }
        header[0] = header[0].replacingOccurrences(of: "\u{FEFF}", with: "")
        guard Set(header).count == header.count else { throw DatasetError.malformedCSV(url) }
        return try records.dropFirst().map { fields in
            guard fields.count == header.count else { throw DatasetError.malformedCSV(url) }
            return Dictionary(uniqueKeysWithValues: zip(header, fields))
        }
    }

    init(root: URL, selectedKeys: Set<Int>? = nil, exclusive: Bool = false, forceKey: Bool = false) throws {
        let fm = FileManager.default
        let explicit = ["val", "validation"].contains { name in
            var directory: ObjCBool = false
            return fm.fileExists(atPath: root.appendingPathComponent(name).path, isDirectory: &directory) && directory.boolValue
        }
        let files = (fm.enumerator(at: root, includingPropertiesForKeys: nil)?.allObjects as? [URL] ?? [])
            .filter { $0.lastPathComponent == "frames.csv" }.sorted { $0.path < $1.path }
        var train: [Sample] = [], val: [Sample] = []
        for file in files {
            let session = file.deletingLastPathComponent()
            let eventFile = session.appendingPathComponent("events.csv")
            guard fm.fileExists(atPath: eventFile.path) else { continue }
            let events = try Self.csv(eventFile)
            guard events.contains(where: { $0["type"] == "key_down" || $0["type"] == "key_up" }) else { continue }
            let frames = try Self.csv(file).map { row -> (Double, [String: String]) in
                guard let t = Double(row["t"] ?? ""), t.isFinite else { throw DatasetError.invalidRecording(file) }
                return (t, row)
            }.sorted { $0.0 < $1.0 }
            guard frames.count > 1, frames[0].1["held_keys"] != nil else { continue }
            let metadata = session.appendingPathComponent("metadata.json")
            var cutoff = 0.0
            if fm.fileExists(atPath: metadata.path) {
                let object = try JSONSerialization.jsonObject(with: Data(contentsOf: metadata)) as? [String: Any]
                cutoff = (object?["correction"] as? [String: Any])?["context_only_until_seconds"] as? Double ?? 0
            }
            let presses = events.enumerated().compactMap { index, event -> (Double, Int, Int)? in
                guard event["type"] == "key_down", Double(event["autorepeat"] ?? "0") ?? 0 == 0,
                      let t = Double(event["t"] ?? ""), t.isFinite,
                      let k = Double(event["keycode"] ?? ""), let key = Int(exactly: k) else { return nil }
                return (t, index, key)
            }.sorted { ($0.0, $0.1) < ($1.0, $1.1) }
            var cursor = 0, recent: [Int: Int] = [:], pairs: [Sample] = []
            for (current, next) in zip(frames, frames.dropFirst()) {
                guard current.0 >= cutoff, next.0 > current.0,
                      let name = current.1["file"], !name.isEmpty,
                      let nextName = next.1["file"], !nextName.isEmpty else { continue }
                let image = session.appendingPathComponent(name)
                guard fm.fileExists(atPath: image.path), fm.fileExists(atPath: session.appendingPathComponent(nextName).path) else { continue }
                while cursor < presses.count && presses[cursor].0 <= next.0 {
                    recent[presses[cursor].2] = cursor; cursor += 1
                }
                let held = Set((next.1["held_keys"] ?? "").split(whereSeparator: { $0 == ";" || $0 == "|" }).compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })
                pairs.append(Sample(image: image, keys: held, recent: recent.filter { held.contains($0.key) }))
            }
            if explicit {
                let relative = session.standardizedFileURL.pathComponents.dropFirst(root.standardizedFileURL.pathComponents.count)
                if relative.first == "val" || relative.first == "validation" { val += pairs } else { train += pairs }
            } else if pairs.count >= 3 {
                let cut = max(1, min(pairs.count - 1, Int(Double(pairs.count) * 0.9)))
                train += pairs.prefix(cut); val += pairs.dropFirst(cut)
            } else { train += pairs }
        }
        let observed = train.reduce(into: Set<Int>()) { $0.formUnion($1.keys) }
        let vocabulary = selectedKeys.map { observed.intersection($0) } ?? observed
        guard !vocabulary.isEmpty else { throw DatasetError.emptyVocabulary }
        func filter(_ samples: [Sample]) -> [Sample] {
            samples.compactMap { sample in
                var active = sample.keys.intersection(vocabulary)
                if exclusive && active.count > 1 {
                    guard active.allSatisfy({ sample.recent[$0] != nil }),
                          let latest = active.max(by: { sample.recent[$0]! < sample.recent[$1]! }) else { return nil }
                    active = [latest]
                }
                if exclusive && forceKey && active.isEmpty { return nil }
                return Sample(image: sample.image, keys: active, recent: [:])
            }
        }
        keys = vocabulary.sorted()
        training = filter(train)
        validation = filter(val)
        guard !training.isEmpty, !validation.isEmpty else { throw DatasetError.emptySplit }
    }
}

private struct NativeVisionSeededGenerator: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}

extension NativeVisionDataset {
    func cappedIndices(_ indices: [Int], maximum: Int, seed: UInt64 = 42) -> [Int] {
        guard maximum > 0 else { return indices }
        var rng = NativeVisionSeededGenerator(seed: seed)
        var pools: [Int: Set<Int>] = [:]
        for i in indices {
            for key in training[i].keys { pools[key, default: []].insert(i) }
        }
        var removed = Set<Int>()
        for key in keys.sorted() {
            let candidates = (pools[key] ?? []).sorted()
            while (pools[key]?.count ?? 0) > maximum {
                var chosen = candidates[0]
                for attempt in 0..<3 {
                    repeat { chosen = candidates.randomElement(using: &rng)! } while removed.contains(chosen)
                    if training[chosen].keys.count == 1 || attempt == 2 { break }
                }
                removed.insert(chosen)
                for active in training[chosen].keys { pools[active]?.remove(chosen) }
            }
        }
        return indices.filter { !removed.contains($0) }
    }

    /// Undersampling cap follows the mean of the most frequent selected keys.
    func balancedIndices(topN: Int, samples: [Sample], seed: UInt64 = UInt64.random(in: UInt64.min...UInt64.max)) -> [Int] {
        var rng = NativeVisionSeededGenerator(seed: seed)
        let counts = Dictionary(uniqueKeysWithValues: keys.map { key in
            (key, samples.reduce(0) { $0 + ($1.keys.contains(key) ? 1 : 0) })
        })
        let common = counts.values.filter { $0 > 0 }.sorted(by: >).prefix(max(1, topN))
        let cap = common.isEmpty ? samples.count : max(1, Int((Double(common.reduce(0, +)) / Double(common.count)).rounded(.toNearestOrEven)))
        let situations = samples.map { sample in sample.keys.isEmpty ? [-1] : sample.keys.sorted() }
        let order = samples.indices.shuffled(using: &rng).map { i in
            (i, situations[i].map { counts[$0] ?? samples.count }.min() ?? samples.count)
        }.sorted { $0.1 < $1.1 }
        var used: [Int: Int] = [:], keep: [Int] = []
        for (i, _) in order {
            let active = situations[i]
            let rare = active.contains { $0 != -1 && (counts[$0] ?? Int.max) <= cap }
            if rare || active.allSatisfy({ used[$0, default: 0] < cap }) {
                keep.append(i)
                for key in active { used[key, default: 0] += 1 }
            }
        }
        return keep.shuffled(using: &rng)
    }

    func prepareBatch(samples: [Sample], indices: ArraySlice<Int>, cache: NativeVisionImageCache,
               exclusive: Bool, includeIdle: Bool, flipProbability: Double = 0,
               flipKeys: (Int, Int)? = nil, normalize: Bool = false, workers: Int = 4, augmentation: NativeVisionAugmentation = .init()) throws -> NativeVisionPreparedBatch {
        var urls: [URL] = [], flips: [Bool] = [], binary: [Float] = [], classes: [Int32] = []
        for i in indices {
            let sample = samples[i]
            var active = sample.keys
            let flip = flipKeys != nil && Double.random(in: 0..<1) < flipProbability
            if flip, let (left, right) = flipKeys {
                let l = active.remove(left) != nil, r = active.remove(right) != nil
                if l { active.insert(right) }
                if r { active.insert(left) }
            }
            urls.append(sample.image); flips.append(flip)
            if exclusive {
                if active.isEmpty && includeIdle { classes.append(0) }
                else {
                    guard active.count == 1, let key = active.first, let index = keys.firstIndex(of: key) else {
                        throw DatasetError.invalidRecording(sample.image)
                    }
                    classes.append(Int32(index + (includeIdle ? 1 : 0)))
                }
            } else {
                binary += keys.map { active.contains($0) ? 1 : 0 }
            }
        }
        let pixels = try cache.pixels(urls: urls, flips: flips, normalize: normalize, workers: workers, augmentation: augmentation)
        return NativeVisionPreparedBatch(pixels: pixels, binary: binary, classes: classes,
            count: indices.count, side: cache.side, keyCount: keys.count, exclusive: exclusive)
    }
}

/// CPU-only payload; MLX tensors are materialized on the training thread.
struct NativeVisionPreparedBatch: Sendable {
    let pixels: [Float]
    let binary: [Float]
    let classes: [Int32]
    let count: Int
    let side: Int
    let keyCount: Int
    let exclusive: Bool

    func tensors() -> (MLXArray, MLXArray) {
        (MLXArray(pixels, [count, side, side, 3]),
         exclusive ? MLXArray(classes) : MLXArray(binary, [count, keyCount]))
    }
}

/// Ordered, bounded CPU lookahead. Each slot owns its completion signal.
private final class NativeVisionPrefetch: @unchecked Sendable {
    private final class Slot: @unchecked Sendable {
        let ready = DispatchSemaphore(value: 0)
        var result: Result<NativeVisionPreparedBatch, Error>?
    }
    private let queue = DispatchQueue(label: "GameAINet.MLX.image-prefetch", qos: .userInitiated)
    private var slots: [Slot] = []
    func submit(_ work: @escaping @Sendable () throws -> NativeVisionPreparedBatch) {
        let slot = Slot()
        slots.append(slot)
        queue.async {
            slot.result = Result { try work() }
            slot.ready.signal()
        }
    }
    func take() throws -> NativeVisionPreparedBatch {
        guard !slots.isEmpty else { throw NativeVisionImageCache.ImageError.invalidBatch }
        let slot = slots.removeFirst()
        slot.ready.wait()
        guard let result = slot.result else { throw NativeVisionImageCache.ImageError.invalidBatch }
        return try result.get()
    }
    func drain() {
        while !slots.isEmpty { _ = try? take() }
    }
}

extension NativeVisionBaselineTrainer {
    struct Epoch {
        let number: Int
        let trainingLoss: Double
        let validationLoss: Double
        let accuracy: Double
        let trainingSamples: Int
        let validationSamples: Int
        let thresholds: [Float]
        let recordedCounts: [Int]
        let predictedCounts: [Int]
    }
    struct BatchProgress: Sendable {
        let epoch: Int
        let phase: String
        let completed: Int
        let total: Int
        let loss: Double
        let epochETA: Double
        let totalETA: Double
    }
    enum RunError: LocalizedError {
        case invalidConfiguration
        case nonFiniteLoss(epoch: Int, phase: String, batch: Int)
        case nonFinitePredictions(epoch: Int, batch: Int)

        var errorDescription: String? {
            switch self {
            case .invalidConfiguration:
                return "Invalid native Vision Simple training configuration."
            case let .nonFiniteLoss(epoch, phase, batch):
                return "MLX produced a non-finite loss in epoch \(epoch), \(phase) batch \(batch). Training stopped before saving an invalid checkpoint."
            case let .nonFinitePredictions(epoch, batch):
                return "MLX produced non-finite validation predictions in epoch \(epoch), batch \(batch)."
            }
        }
    }

    func run(dataset: NativeVisionDataset, cache: NativeVisionImageCache, epochs: Int,
             batchSize: Int, balanceTopN: Int? = nil, maxControlSamples: Int = 0, includeIdle: Bool = true,
             flipProbability: Double = 0, flipKeys: (Int, Int)? = nil,
             checkpointDirectory: URL? = nil, workers: Int = 4, prefetchSteps: Int = 1, augmentation: NativeVisionAugmentation = .init(),
             startingEpoch: Int = 0, previousBest: Double = .infinity,
             cancelled: () -> Bool, onBatch: (BatchProgress) -> Void = { _ in }, onEpoch: (Epoch) -> Void) throws {
        guard epochs > 0, startingEpoch >= 0, startingEpoch <= Int.max - epochs, batchSize > 0, (0...1).contains(flipProbability) else { throw RunError.invalidConfiguration }
        if flipProbability > 0 {
            guard let (l, r) = flipKeys, l != r, dataset.keys.contains(l), dataset.keys.contains(r) else { throw RunError.invalidConfiguration }
        }
        // Match Python's fixed balanced validation policy when balancing is enabled.
        let validation = balanceTopN.map { dataset.balancedIndices(topN: $0, samples: dataset.validation, seed: 42) } ?? Array(dataset.validation.indices)
        guard !validation.isEmpty else { throw RunError.invalidConfiguration }
        var best = previousBest
        let runStarted = Date()
        for epoch in (startingEpoch + 1)...(startingEpoch + epochs) {
            if cancelled() { return }
            let training = dataset.cappedIndices(balanceTopN.map { dataset.balancedIndices(topN: $0, samples: dataset.training) } ?? dataset.training.indices.shuffled(), maximum: maxControlSamples)
            guard !training.isEmpty else { throw RunError.invalidConfiguration }
            let epochStarted = Date()
            var trainLoss = 0.0, valLoss = 0.0, correct = 0, total = 0
            let trainBatches = (training.count + batchSize - 1) / batchSize
            let valBatches = (validation.count + batchSize - 1) / batchSize
            func report(_ phase: String, _ completed: Int, _ count: Int, _ loss: Double) {
                let done = phase == "train" ? completed : trainBatches + completed
                let fraction = Double(done) / Double(trainBatches + valBatches)
                let elapsed = Date().timeIntervalSince(epochStarted)
                let epochRemaining = elapsed * (1 / max(fraction, 0.000001) - 1)
                let overall = Double(epoch - startingEpoch - 1) + fraction
                let totalRemaining = Date().timeIntervalSince(runStarted) * (Double(epochs) / overall - 1)
                onBatch(BatchProgress(epoch: epoch, phase: phase, completed: completed, total: count,
                    loss: loss, epochETA: max(0, epochRemaining), totalETA: max(0, totalRemaining)))
            }
            let exclusiveMode = exclusive
            let prepare: @Sendable (Int) throws -> NativeVisionPreparedBatch = { start in
                try dataset.prepareBatch(samples: dataset.training,
                    indices: training[start..<min(start + batchSize, training.count)], cache: cache,
                    exclusive: exclusiveMode, includeIdle: includeIdle, flipProbability: flipProbability,
                    flipKeys: flipKeys, workers: workers, augmentation: augmentation)
            }
            // Limit queued float32 image payloads to approximately 512 MiB.
            let batchBytes = max(1, batchSize * cache.side * cache.side * 3 * MemoryLayout<Float>.stride)
            let depth = max(0, min(prefetchSteps, 16, 536_870_912 / batchBytes))
            let pipeline = NativeVisionPrefetch()
            defer { pipeline.drain() }
            if depth > 0 {
                for start in stride(from: 0, to: min(training.count, depth * batchSize), by: batchSize) {
                    pipeline.submit { try prepare(start) }
                }
            }
            for start in stride(from: 0, to: training.count, by: batchSize) {
                if cancelled() { return }
                let batch = try depth > 0 ? pipeline.take() : prepare(start)
                let next = start + depth * batchSize
                if depth > 0 && next < training.count { pipeline.submit { try prepare(next) } }
                let (x, y) = batch.tensors()
                let loss = trainBatch(images: x, targets: y)
                let completed = start / batchSize + 1
                guard loss.isFinite else {
                    throw RunError.nonFiniteLoss(epoch: epoch, phase: "training", batch: completed)
                }
                trainLoss += Double(loss) * Double(batch.count)
                if completed == 1 || completed % 10 == 0 || completed == trainBatches {
                    report("train", completed, trainBatches, trainLoss / Double(start + batch.count))
                }
            }
            var probabilities: [Float] = [], targets: [Float] = []
            var recordedCounts = Array(repeating: 0, count: dataset.keys.count)
            var predictedCounts = recordedCounts
            model.train(false)
            let prepareValidation: @Sendable (Int) throws -> NativeVisionPreparedBatch = { start in
                try dataset.prepareBatch(samples: dataset.validation,
                    indices: validation[start..<min(start + batchSize, validation.count)], cache: cache,
                    exclusive: exclusiveMode, includeIdle: includeIdle, workers: workers)
            }
            if depth > 0 {
                for start in stride(from: 0, to: min(validation.count, depth * batchSize), by: batchSize) {
                    pipeline.submit { try prepareValidation(start) }
                }
            }
            for start in stride(from: 0, to: validation.count, by: batchSize) {
                if cancelled() { return }
                let batch = try depth > 0 ? pipeline.take() : prepareValidation(start)
                let next = start + depth * batchSize
                if depth > 0 && next < validation.count { pipeline.submit { try prepareValidation(next) } }
                let (x, y) = batch.tensors()
                let logits = model(x)
                let value = exclusive ? crossEntropy(logits: logits, targets: y, reduction: .mean) :
                    binaryCrossEntropy(logits: logits, targets: y, withLogits: true, reduction: .mean)
                eval(value, logits)
                let loss = value.item(Float.self)
                let completed = start / batchSize + 1
                guard loss.isFinite else {
                    throw RunError.nonFiniteLoss(epoch: epoch, phase: "validation", batch: completed)
                }
                valLoss += Double(loss) * Double(batch.count)
                if completed == 1 || completed % 10 == 0 || completed == valBatches {
                    report("validation", completed, valBatches, valLoss / Double(start + batch.count))
                }
                if exclusive {
                    let predicted = argMax(logits, axis: 1).asArray(Int32.self)
                    let recorded = y.asArray(Int32.self)
                    correct += zip(predicted, recorded).filter { $0.0 == $0.1 }.count
                    total += recorded.count
                    let offset = includeIdle ? 1 : 0
                    for value in recorded { let k = Int(value) - offset; if recordedCounts.indices.contains(k) { recordedCounts[k] += 1 } }
                    for value in predicted { let k = Int(value) - offset; if predictedCounts.indices.contains(k) { predictedCounts[k] += 1 } }
                } else {
                    let batchProbabilities = sigmoid(logits).asArray(Float.self)
                    guard batchProbabilities.allSatisfy({ $0.isFinite }) else {
                        throw RunError.nonFinitePredictions(epoch: epoch, batch: completed)
                    }
                    probabilities += batchProbabilities
                    targets += y.asArray(Float.self)
                }
            }
            let thresholds = exclusive ? [] : NativeMLPTrainer.calibrate(probabilities: probabilities, targets: targets, keys: dataset.keys.count)
            if !exclusive {
                for i in targets.indices {
                    let k = i % dataset.keys.count
                    let actual = targets[i] > 0, predicted = probabilities[i] >= thresholds[k]
                    if actual { recordedCounts[k] += 1 }
                    if predicted { predictedCounts[k] += 1 }
                }
                let width = dataset.keys.count
                for start in stride(from: 0, to: targets.count, by: width) {
                    if (0..<width).allSatisfy({ (targets[start+$0] > 0) == (probabilities[start+$0] >= thresholds[$0]) }) { correct += 1 }
                }
                total = targets.count / width
            }
            let meanValidation = valLoss / Double(validation.count)
            if let directory = checkpointDirectory {
                try saveWeights(to: directory.appendingPathComponent("latest.safetensors"), keys: dataset.keys,
                    includeIdle: includeIdle, epoch: epoch, validationLoss: meanValidation, thresholds: thresholds, imageSide: cache.side)
                if meanValidation < best {
                    try saveWeights(to: directory.appendingPathComponent("best.safetensors"), keys: dataset.keys,
                        includeIdle: includeIdle, epoch: epoch, validationLoss: meanValidation, thresholds: thresholds, imageSide: cache.side)
                    best = meanValidation
                }
            }
            onEpoch(Epoch(number: epoch, trainingLoss: trainLoss / Double(training.count),
                validationLoss: valLoss / Double(validation.count), accuracy: Double(correct) / Double(max(1, total)),
                trainingSamples: training.count, validationSamples: validation.count, thresholds: thresholds, recordedCounts: recordedCounts, predictedCounts: predictedCounts))
        }
    }
}

extension NativeVisionBaselineTrainer {
    enum CheckpointError: LocalizedError {
        case invalidHeader
        case incompatibleMetadata(String)

        var errorDescription: String? {
            switch self {
            case .invalidHeader: return "Invalid SafeTensors checkpoint header."
            case .incompatibleMetadata(let field): return "MLX checkpoint is incompatible: \(field)."
            }
        }
    }

    /// Read only the bounded SafeTensors JSON header, not the tensor payload.
    static func checkpointMetadata(at url: URL) throws -> [String: String] {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let prefix = try handle.read(upToCount: 8), prefix.count == 8 else {
            throw CheckpointError.invalidHeader
        }
        let length = prefix.enumerated().reduce(UInt64(0)) { result, byte in
            result | (UInt64(byte.element) << (byte.offset * 8))
        }
        guard length > 0, length <= 16 * 1024 * 1024,
              let header = try handle.read(upToCount: Int(length)), header.count == Int(length),
              let object = try JSONSerialization.jsonObject(with: header) as? [String: Any],
              let metadata = object["__metadata__"] as? [String: String] else {
            throw CheckpointError.invalidHeader
        }
        return metadata
    }

    /// Validate semantic compatibility, including output class ordering.
    func restoreCheckpoint(from url: URL, keys: [Int], includeIdle: Bool, imageSide: Int) throws {
        let metadata = try Self.checkpointMetadata(at: url)
        let required = [
            "backend": "mlx-swift", "mode": "simple", "backbone": backbone,
            "keys": keys.map { String($0) }.joined(separator: ","),
            "exclusive": String(exclusive), "includeIdle": String(includeIdle),
            "imageSide": String(imageSide), "normalized": "false"
        ]
        for (field, value) in required where metadata[field] != value {
            throw CheckpointError.incompatibleMetadata(field)
        }
        try loadWeights(from: url)
    }

    /// Restore the model and optimizer at an epoch boundary.
    func resumeCheckpoint(from url: URL, keys: [Int], includeIdle: Bool, imageSide: Int) throws -> Int {
        let metadata = try Self.checkpointMetadata(at: url)
        guard metadata["optimizerIncluded"] == "true",
              metadata["optimizer"] == "native-adamw-uncorrected-v1",
              let epochText = metadata["epoch"], let epoch = Int(epochText), epoch > 0 else {
            throw CheckpointError.incompatibleMetadata("optimizer or epoch")
        }
        let arrays = try MLX.loadArrays(url: url)
        let firstPrefix = "__optimizer__.first."
        let secondPrefix = "__optimizer__.second."
        let first = Dictionary(uniqueKeysWithValues: arrays.filter { $0.key.hasPrefix(firstPrefix) }
            .map { (String($0.key.dropFirst(firstPrefix.count)), $0.value) })
        let second = Dictionary(uniqueKeysWithValues: arrays.filter { $0.key.hasPrefix(secondPrefix) }
            .map { (String($0.key.dropFirst(secondPrefix.count)), $0.value) })
        try restoreCheckpoint(from: url, keys: keys, includeIdle: includeIdle, imageSide: imageSide)
        try optimizer.restore(first: first, second: second, model: model)
        return epoch
    }

    /// Weight-only warm start. The optimizer is intentionally not restored.
    /// Validate the complete parameter layout before modifying the model.
    func loadWeights(from url: URL) throws {
        let arrays = try MLX.loadArrays(url: url).filter { !$0.key.hasPrefix("__optimizer__.") }
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        guard Set(arrays.keys) == Set(expected.keys),
              arrays.allSatisfy({ expected[$0.key]?.shape == $0.value.shape }) else {
            throw NativeMLPDataset.DatasetError.invalidDimensions
        }
        model.update(parameters: ModuleParameters.unflattened(arrays.map { ($0.key, $0.value) }))
        eval(model.parameters())
    }

    func saveWeights(to url: URL, keys: [Int], includeIdle: Bool, epoch: Int,
                     validationLoss: Double, thresholds: [Float], imageSide: Int) throws {
        let directory = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let temporary = directory.appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: temporary) }
        // MLX Swift 0.31.3 BatchNorm stores running_mean and running_var as
        // frozen parameters. Use parameters(), not trainableParameters(), to
        // preserve these statistics along with the trainable weights.
        let parameters = model.parameters()
        eval(parameters)
        var arrays = Dictionary(uniqueKeysWithValues: parameters.flattened())
        for (key, value) in optimizer.first { arrays["__optimizer__.first." + key] = value }
        for (key, value) in optimizer.second { arrays["__optimizer__.second." + key] = value }
        try MLX.save(arrays: arrays, metadata: [
            "backend": "mlx-swift", "mode": "simple", "backbone": backbone,
            "keys": keys.map { String($0) }.joined(separator: ","), "exclusive": String(exclusive),
            "includeIdle": String(includeIdle), "imageSide": String(imageSide), "normalized": "false",
            "epoch": String(epoch), "validationLoss": String(validationLoss),
            "parameterScope": "all-including-frozen",
            "thresholds": thresholds.map { String($0) }.joined(separator: ","), "optimizerIncluded": "true",
            "optimizer": "native-adamw-uncorrected-v1", "learningRate": String(optimizer.learningRate)
        ], url: temporary)
        if FileManager.default.fileExists(atPath: url.path) {
            _ = try FileManager.default.replaceItemAt(url, withItemAt: temporary)
        } else { try FileManager.default.moveItem(at: temporary, to: url) }
    }
}
#endif
