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
        manifest = m
        features = x
        labels = y
        training = train
        validation = val
    }

    func batch(_ indices: ArraySlice<Int>) -> (MLXArray, MLXArray) {
        let width = manifest.features, keys = manifest.keys.count
        var x: [Float] = [], y: [Float] = []
        x.reserveCapacity(indices.count * width)
        y.reserveCapacity(indices.count * keys)
        for i in indices {
            x.append(contentsOf: features[(i * width)..<((i + 1) * width)])
            y.append(contentsOf: labels[(i * keys)..<((i + 1) * keys)])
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
                       cancelled: () -> Bool,
                       onEpoch: (EpochResult) -> Void) throws {
        guard case .multilabel = objective, epochs > 0, batchSize > 0 else {
            throw NativeMLPDataset.DatasetError.invalidBatch
        }
        for epoch in 1...epochs {
            if cancelled() { return }
            let indices = dataset.training.shuffled()
            var trainSum: Double = 0, valSum: Double = 0
            for start in stride(from: 0, to: indices.count, by: batchSize) {
                if cancelled() { return }
                let batch = indices[start..<min(start + batchSize, indices.count)]
                let (x, y) = dataset.batch(batch)
                trainSum += Double(trainBatch(inputs: x, targets: y)) * Double(batch.count)
            }
            let validation = dataset.validation
            for start in stride(from: 0, to: validation.count, by: batchSize) {
                if cancelled() { return }
                let batch = validation[start..<min(start + batchSize, validation.count)]
                let (x, y) = dataset.batch(batch)
                valSum += Double(validationLoss(inputs: x, targets: y)) * Double(batch.count)
            }
            onEpoch(EpochResult(epoch: epoch,
                trainingLoss: Float(trainSum / Double(indices.count)),
                validationLoss: Float(valSum / Double(validation.count))))
        }
    }
}
#endif
