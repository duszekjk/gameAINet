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
            return mean(maximum(logits, 0) - logits * y + log1p(exp(-abs(logits))))
        case .exclusive:
            // Integer class indices, including idle if configured.
            return mean(crossEntropy(logits: logits, targets: y))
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
#endif
