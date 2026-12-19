import Foundation

#if canImport(MLX) && canImport(MLXNN) && canImport(MLXOptimizers)
import MLX
import MLXNN
import MLXOptimizers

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
    enum Objective {
        case multilabel
        case exclusive
    }

    let model: NativeMLP
    let optimizer: AdamW
    let objective: Objective

    init(input: Int, hidden: [Int], output: Int, dropout: Float,
         learningRate: Float, objective: Objective) {
        self.model = NativeMLP(input: input, hidden: hidden, output: output, dropout: dropout)
        self.optimizer = AdamW(learningRate: learningRate)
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
        eval(model.parameters(), optimizer.state, value)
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
    func balancedTrainingIndices() -> [Int] {
        let keys = manifest.keys.count
        func active(_ i: Int) -> [Int] {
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
    }

    /// Initial multilabel epoch runner. Exclusive targets require timestamp-based
    /// conflict resolution and are deliberately not silently approximated.
    func runMultilabel(dataset: NativeMLPDataset, epochs: Int, batchSize: Int,
                       flipProbability: Double = 0, flipLeft: Int? = nil, flipRight: Int? = nil,
                       checkpointDirectory: URL? = nil,
                       cancelled: () -> Bool,
                       onEpoch: (EpochResult) -> Void) throws {
        guard case .multilabel = objective, epochs > 0, batchSize > 0 else {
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
        var best = Float.infinity
        for epoch in 1...epochs {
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
            for start in stride(from: 0, to: validation.count, by: batchSize) {
                if cancelled() { return }
                let batch = validation[start..<min(start + batchSize, validation.count)]
                let (x, y) = dataset.batch(batch)
                valSum += Double(validationLoss(inputs: x, targets: y)) * Double(batch.count)
            }
            let trainLoss = Float(trainSum / Double(indices.count))
            let valLoss = Float(valSum / Double(validation.count))
            guard trainLoss.isFinite, valLoss.isFinite else { throw NativeMLPDataset.DatasetError.invalidValues }
            if let directory = checkpointDirectory {
                try saveWeights(to: directory.appendingPathComponent("latest.safetensors"), epoch: epoch, validationLoss: valLoss)
                if valLoss < best {
                    try saveWeights(to: directory.appendingPathComponent("best.safetensors"), epoch: epoch, validationLoss: valLoss)
                    best = valLoss
                }
            }
            onEpoch(EpochResult(epoch: epoch, trainingLoss: trainLoss, validationLoss: valLoss))
        }
    }
}
 
extension NativeMLPTrainer {
    /// Weight-only checkpoint for inference or initialization, not optimizer resume.
    func saveWeights(to url: URL, epoch: Int, validationLoss: Float) throws {
        let directory = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let temporary = directory.appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: temporary) }
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MLX.save(arrays: arrays, metadata: [
            "backend": "mlx-swift", "mode": "mlp", "epoch": String(epoch),
            "validationLoss": String(validationLoss), "optimizerIncluded": "false"
        ], url: temporary)
        if FileManager.default.fileExists(atPath: url.path) {
            _ = try FileManager.default.replaceItemAt(url, withItemAt: temporary)
        } else {
            try FileManager.default.moveItem(at: temporary, to: url)
        }
    }

    func loadWeights(from url: URL) throws {
        let arrays = try MLX.loadArrays(url: url)
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        guard Set(arrays.keys) == Set(expected.keys),
              arrays.allSatisfy({ expected[$0.key]?.shape == $0.value.shape }) else {
            throw NativeMLPDataset.DatasetError.invalidDimensions
        }
        model.update(parameters: ModuleParameters.unflattened(arrays.map { ($0.key, $0.value) }))
        eval(model.parameters())
    }
}
#endif
