# Teaching project: MLP imitation learning in a racing game

**Status:** Original planning notes. The separate macOS implementation is documented in [training/MLP.md](../training/MLP.md). The Windows prototype on the windows-labs branch still has its older 10-slot protocol.

## Goal

Create a simpler, classroom-oriented variant of GameAINet for a neural-networks course. Students should experiment with **fully connected multilayer perceptrons (MLPs)** rather than having to build a convolutional image-processing pipeline. The task is to learn keyboard controls from recorded racing-game demonstrations, then run student models in the game to see how they perform.

This is a **future project**. The racing game, course exercises, assessment criteria, and exact implementation will be decided later.

## Agreed direction

1. **Reuse recordings.** GameAINet already captures screenshots and keyboard input. Use recorded frames and associated key states/actions to construct a supervised dataset.
2. **Preprocess images into structured features.** Use an existing object detector or other off-the-shelf vision technique to extract bounding boxes. Students should not need to implement the detector. Encode detections into a fixed-length numeric vector for the MLP.
3. **Cap object slots at 15.** Each slot represents a detected object, including its class and bounding-box position and size. Fewer than 15 detections must still produce a constant-size input. The exact class vocabulary, confidence handling, ordering, and missing-object encoding remain to be decided.
4. **No pose detection for the initial racing-game version.** Human pose coordinates (up to three people, including zero people) were considered as an alternative general-purpose feature source, but are not needed for the simpler racing-game exercise.
5. **Use a student-designed MLP.** The teaching focus is on dense layers and neural-network architecture choices, not on CNNs or the more complicated recurrent/autoregressive GameAINet model.
6. **Predict keyboard actions only.** The racing-game variant does not need mouse predictions or 30 future events. A small set of key-press/held-key outputs is sufficient; simultaneous keys should be representable.
7. **Evaluate student submissions in the game.** Students submit trained models/results, and the instructor runs them with the same feature-extraction and keyboard-control interface to compare behavior.

## Candidate data contract — proposed, not finalized

A possible per-object encoding in the original plan was (the implemented encoding uses the loaded detector's full class vocabulary, so its dimension varies):

| Field | Dimensions | Notes |
| --- | ---: | --- |
| Object class | 8 | One-hot; example class count only |
| Bounding-box center | 2 | Normalized x, y |
| Bounding-box size | 2 | Normalized width, height |
| Detection confidence | 1 | If supplied by detector |
| Presence flag | 1 | Distinguishes empty slots |
| **Total per slot** | **14** | |
| **15 slots** | **210** | Fixed-length vector |

These numbers are **illustrative** except for the proposed cap of fifteen boxes. Empty slots could be zero-filled with a zero presence flag. A deterministic ordering of detections is necessary; the ordering rule is undecided. The object detector and class taxonomy are also undecided.

Bounding boxes alone may not represent road curvature or lane geometry. Depending on the chosen game, additional road-position features may be necessary.

### Candidate output contract

One binary target per relevant control key (for example accelerate, brake, left, right), allowing simultaneous actions. The precise keys, frame/action synchronization, activation thresholds, and inference frequency depend on the game and remain open.

MSE and binary cross-entropy are possible training objectives; no loss-function requirement has been finalized for the class.

## Proposed teaching workflow

1. Record demonstrations with GameAINet.
2. Run a consistent pretrained detection/preprocessing pipeline over the frames.
3. Export aligned fixed-size feature vectors and keyboard targets, with training and validation partitions.
4. Give students the data format and baseline training/evaluation interface.
5. Let students design, train, and compare MLP architectures.
6. Load their submissions through a standardized inference interface and demonstrate gameplay.

For safety and reproducibility, prefer a defined architecture/configuration plus weights format over executing arbitrary submitted Python objects. A live evaluation must use **the same feature definitions and normalization** as dataset generation.

## Open decisions

- Which racing game to use, and its control scheme.
- Object detector, object classes, ordering, confidence filtering, and handling of more than ten detections.
- Whether to add lane/road geometry features.
- Dataset size, sampling rate, train/validation split, and labels for held keys versus key transitions.
- Exact MLP input/output dimensions and baseline architecture.
- Student submission format, runtime isolation, evaluation protocol, and grading.
- Whether to integrate the teaching pipeline into the existing app UI or expose it as a separate script/module.

## Scope boundary

Do not replace or simplify the existing advanced GameAINet training pipeline. This is a separate planned educational workflow that may reuse the recorder, preprocessing, and inference infrastructure.
