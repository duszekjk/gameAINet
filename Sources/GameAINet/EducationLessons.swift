import SwiftUI
import Charts
#if os(macOS)
import AppKit
#endif
import CoreImage
import CoreImage.CIFilterBuiltins
import UniformTypeIdentifiers

/// Offline lesson copy. External links are optional reading only: the lessons themselves work offline.
struct EducationLesson {
    let definition: String
    let equation: String
    let symbols: String
    let example: String
    let tradeoffs: String
    let gameAINet: String
    let reference: String
    let url: String
    let related: [String]
}

enum EducationLessons {
    static let all: [String: EducationLesson] = {
        var lessons: [String: EducationLesson] = [:]
        func add(_ id: String, _ definition: String, _ equation: String, _ symbols: String, _ example: String, _ tradeoffs: String, _ app: String, _ ref: String, _ url: String, _ related: [String] = []) {
            lessons[id] = EducationLesson(definition: definition, equation: equation, symbols: symbols, example: example, tradeoffs: tradeoffs, gameAINet: app, reference: ref, url: url, related: related)
        }
        let deep = "https://www.deeplearningbook.org/"
        let metrics = "https://scikit-learn.org/stable/modules/model_evaluation.html"
        let torch = "https://docs.pytorch.org/docs/stable/"
        let yolo = "https://docs.ultralytics.com/tasks/detect/"
        add("driving-keys",
            "Driving keys map predicted action channels to physical keyboard keycodes rather than printable characters. Several keys can be held simultaneously.",
            "action = (accelerate, brake, left, right[, handbrake])",
            "Each component is a binary held-key state; keycode identifiers are platform dependent.",
            "Arrow key preset on macOS: accelerate 126, brake 125, left 123 and right 124. A left turn while accelerating activates two channels.",
            "Wrong bindings can make an otherwise correct model appear to fail. Check the game’s controls before playback.",
            "GameAINet offers arrow, WASD, IJKL or custom codes. It drives keyboard inputs, not a physical joystick.",
            "Apple Developer, Events and Input Monitoring",
            "https://developer.apple.com/documentation/appkit/nsevent", ["keyboard-classes","threshold"])
        add("driving-assistance",
            "Driving assistance adds rule-based interventions to model control. This is a separate control policy, not an improvement to the learned model.",
            "control = policy(prediction, measured speed, recent actions)",
            "The policy may depend on OCR-derived speed and inference ticks; it is not a continuous-time safety guarantee.",
            "A stalled vehicle may trigger a predefined recovery action when reliable speed OCR reports zero.",
            "Incorrect OCR or delayed screenshots can trigger an inappropriate action. Assistance should be tested independently.",
            "The app's assistance requires valid live speedometer OCR; settings are applied when playback starts.",
            "Sutton and Barto (2018), Reinforcement Learning: An Introduction, Chapter 1 (free text)",
            "http://incompleteideas.net/book/the-book-2nd.html", ["ocr","latency","threshold"])
        add("capture-source",
            "The capture source is the selected screen or application window from which screenshots are recorded and used during inference.",
            "crop aspect ratio = crop width / crop height",
            "Width and height are measured in pixels; a centered crop discards content outside the selected region.",
            "Cropping a 1920×1080 frame to 4:3 while retaining its full height leaves 1440×1080 pixels before resizing.",
            "If the minimap or road edges are cropped away, the model never receives that information.",
            "The recorder centers the crop and preserves the chosen aspect ratio; final saved resolution is configured separately.",
            "Apple Developer, ScreenCaptureKit",
            "https://developer.apple.com/documentation/screencapturekit", ["resolution","fps","preprocessing"])
        add("recorded-controls",
            "Recording captures key transitions and held states aligned with screenshots. Key events are not limited to screenshot instants.",
            "held(t) = {k | press(k) ≤ t < release(k)}",
            "t is a timestamp; k is a physical keycode. The formula assumes matching key-down and key-up events.",
            "At a screenshot between a left-key press and release, the left-key target is 1 even if no transition occurred on that frame.",
            "Dropped events, focus changes or misaligned clocks contaminate target labels.",
            "The app stores physical keycodes and records events independently of the screenshot sampling rate.",
            "Apple Developer, NSEvent",
            "https://developer.apple.com/documentation/appkit/nsevent", ["keyboard-classes","fps"])
        add("quality",
            "A target training quality level is a stopping or progress criterion, not proof that the model drives successfully.",
            "stop if monitored metric ≤ target (for loss)",
            "The inequality direction depends on the selected metric; a lower loss is usually better.",
            "A target loss of 0.1 would be reached after an epoch reports 0.09, but only under the same loss definition and scaling.",
            "Training and validation losses need not move together. A model can overfit or exploit an easy but unhelpful objective.",
            "GameAINet forecasts quality using recent completed epochs; validation is the primary signal, not actual in-game success.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 11",
            deep, ["loss","gap","standardized-evaluation"])
        add("tbptt",
            "Truncated backpropagation through time (TBPTT) differentiates a recurrent network through a bounded sequence of steps, then detaches the state from the gradient graph.",
            "∂L/∂θ ≈ gradient through the last K recurrent transitions",
            "K is the truncation window in frames; the recurrent state can live much longer than K.",
            "With K=4, gradient history covers at most four consecutive recurrent steps before detachment.",
            "Larger K can capture longer dependencies but raises memory cost; small K misses distant credit assignment.",
            "GameAINet keeps per-session recurrent memory across frames while bounding gradient history separately.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 10",
            deep, ["gru","gradient-accumulation"])
        add("prefetch",
            "Prefetch prepares upcoming data on CPU before the trainer needs it, overlapping data preparation with compute.",
            "effective step time ≈ max(data preparation time, compute time)",
            "This is an idealized overlap limit; synchronization, memory bandwidth and worker overhead add latency.",
            "If decoding takes 40 ms and training takes 80 ms, perfect overlap can approach 80 ms rather than 120 ms.",
            "Too many workers or prefetched batches can increase RAM pressure and contention.",
            "The app exposes CPU prefetch worker and queued-step settings; zero queued steps disables step prefetch.",
            "PyTorch documentation, Data Loading",
            "https://docs.pytorch.org/docs/stable/data.html", ["cache","latency"])
        add("epochs",
            "An epoch is one complete traversal of the training samples as defined by the dataset loader, not a fixed number of seconds.",
            "updates per epoch ≈ ceil(N/B) / A",
            "N is training sample count; B is microbatch size; A is gradient-accumulation steps. The relation is illustrative for an ordinary sample-based loader.",
            "For N=1,000 samples and B=100, ten minibatches form one epoch; with accumulation over two batches there are about five optimizer updates.",
            "More epochs create more learning opportunities but also overfitting risk. Compare validation trends rather than an arbitrary epoch count.",
            "Training duration and additional epochs when resuming are configurable in GameAINet; recurrent streams alter the simple counting example.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 8",
            deep, ["batch-size","gap","checkpoint"])
        add("batch-size",
            "Batch size is how many training examples or active streams a training operation processes together. It changes memory use and gradient noise.",
            "g_batch = (1/B) Σᵢ ∇ℓᵢ(θ)",
            "B is the number of examples in this simplified independent-sample equation; ℓᵢ is each example's loss.",
            "Four examples with scalar gradients 1, 2, 3 and 6 have average gradient 3.",
            "Larger batches often consume more memory; very small batches produce noisier gradient estimates.",
            "In the advanced recurrent trainer, batch size bounds concurrent session streams, not simply arbitrary independent frames. The MLP has an ordinary minibatch setting.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 8",
            deep, ["epochs","gradient-accumulation"])
        add("gradient-accumulation",
            "Gradient accumulation adds gradients across several forward/backward steps before making an optimizer update.",
            "g = (1/A) Σⱼ gⱼ; θ ← optimizer(θ,g)",
            "A counts accumulation steps; gⱼ is each microstep gradient. Exact normalization depends on the implemented loss reduction.",
            "Accumulating four appropriately normalized microbatch gradients produces approximately one update using four microbatches.",
            "Accumulation saves activation memory relative to one large concurrent batch but does not make different batch statistics or optimizer schedules identical.",
            "Advanced Vision's labeled control aggregates recurrent frame gradients before each optimizer step; its profiling control is separate.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 8",
            deep, ["batch-size","tbptt"])
        add("dropout",
            "Dropout randomly masks selected activations during training to reduce reliance on any single feature. Evaluation normally disables random masking.",
            "h̃ = m ⊙ h / (1 − p)",
            "Each m component is Bernoulli(1−p); p is the masking probability. This is inverted dropout.",
            "With p=0.25, each feature has 75% chance to remain active during a training step.",
            "Excessive dropout can erase control history or visual signals and cause underfitting.",
            "Advanced Vision offers separate current-frame encoded-feature and control-history dropout. Its existing notes specify that past predictions remain available.",
            "Srivastava et al. (2014), Dropout: A Simple Way to Prevent Neural Networks from Overfitting",
            "https://jmlr.org/papers/v15/srivastava14a.html", ["augmentation","gap"])
        add("augmentation",
            "Data augmentation transforms training examples while retaining appropriate labels, encouraging robustness to nonessential visual changes.",
            "x′ = T(x); target(x′) = target(x) when T preserves the task",
            "T may change brightness, contrast, saturation, hue and sharpness; label preservation is an assumption.",
            "Apply the same brightness change to a frame and its historical frames so the recurrent input does not see artificial flicker.",
            "Strong hue or brightness changes can hide traffic lights or invalidate visual cues. Validation should use unmodified samples.",
            "GameAINet samples one session-level color adjustment per epoch and leaves validation unchanged. The UI previews the factor extremes.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 7",
            deep, ["dropout","preprocessing"])
        add("initialization",
            "Initialization chooses model parameters before training: random weights, pretrained image features or a compatible checkpoint.",
            "Var(W) ≈ 2 / fan_in (He initialization for ReLU layers)",
            "fan_in is the number of inputs to a weight layer; other activations call for other initialization schemes.",
            "For a ReLU layer with 128 inputs, the illustrative target variance is 2/128.",
            "Incompatible tensor shapes prevent weight loading; even compatible weights may be unsuitable for a changed task.",
            "GameAINet distinguishes new-model initialization from resuming training; checkpoint compatibility includes vocabulary and visual architecture.",
            "He et al. (2015), Delving Deep into Rectifiers, ICCV",
            "https://arxiv.org/abs/1502.01852", ["encoder","checkpoint"])
        add("encoder",
            "A visual encoder converts pixels into learned feature vectors. Convolutional and mobile architectures differ in parameter count, throughput and representation quality.",
            "z = encoder(image); z ∈ ℝᵈ",
            "d is the embedding dimension, selected by architecture; parameters and shapes must match a saved checkpoint.",
            "A 224×224×3 frame can become a compact feature vector, which recurrent or dense layers then consume.",
            "A larger encoder can capture more visual detail but costs more memory and computation; a different width can invalidate checkpoints.",
            "GameAINet provides CNN, ResNet, MobileNet and EfficientNet choices; Advanced Vision shares image features across its recurrent sequence.",
            "He et al. (2016), Deep Residual Learning for Image Recognition",
            "https://arxiv.org/abs/1512.03385", ["advanced","simple","fusion"])
        add("fusion",
            "Feature fusion combines information from multiple modalities, such as visual features, keyboard history, mouse history and preceding predictions.",
            "h = f([z_image; z_controls; z_previous])",
            "Brackets denote concatenation; f is a learned projection or network. Input dimensions must be consistent.",
            "A racing frame may suggest turning left while actual pressed keys reveal that the car is already braking.",
            "Misaligned timestamps or missing modalities cause misleading correlations; missing values require an explicit encoding.",
            "The advanced model fuses shared visual features, control history and previous predictions before recurrent processing.",
            "Baltrušaitis, Ahuja and Morency (2019), Multimodal Machine Learning: A Survey and Taxonomy",
            "https://arxiv.org/abs/1705.09406", ["advanced","gru","recorded-controls"])
        add("gru",
            "A gated recurrent unit (GRU) maintains a hidden state and uses gates to combine new information with past context.",
            "hₜ = (1 − zₜ) ⊙ nₜ + zₜ ⊙ hₜ₋₁",
            "h is hidden state, z is update gate, n is candidate state, t is frame index; this common formulation varies by implementation.",
            "A road curve can continue influencing steering after the camera briefly loses the road edge.",
            "State can drift across long recordings, and training through lengthy sequences is expensive.",
            "Advanced Vision carries its recurrent state across a session; gradient windows are separately truncated by TBPTT.",
            "Cho et al. (2014), Learning Phrase Representations using RNN Encoder–Decoder",
            "https://arxiv.org/pdf/1406.1078", ["advanced","tbptt","fusion"])
        add("advanced",
            "Advanced Vision uses image encoding together with temporal state and recorded control context to predict future keyboard and mouse actions.",
            "predictionₜ = head(GRU(fusion(encoder(frameₜ), historyₜ, previousₜ)))",
            "This is a conceptual data-flow diagram, not an exact layer-by-layer tensor specification.",
            "Unlike a one-frame classifier, it can use recent motion and previous actions to disambiguate a turn.",
            "It is more expressive but harder to train and debug than a stateless classifier; its action loss is not comparable to MLP BCE.",
            "The project has shared visual encoding, recurrent memory, recent actual actions and preceding predicted actions; consult the architecture viewer for current tensor shapes.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapters 9–10",
            deep, ["encoder","fusion","gru","loss"])
        add("simple",
            "Simple Vision maps a single screenshot to independently predicted held-key outputs. It has no recurrent memory in its prediction interface.",
            "p(k held | image) = sigmoid(f_k(image))",
            "f_k is the logit for key k; sigmoid maps a logit to probability in [0,1].",
            "A frame of a left bend may produce accelerate=0.9 and left=0.8 at the same time.",
            "One frame cannot distinguish visually identical states requiring different actions because of earlier motion.",
            "GameAINet learns the active keyboard vocabulary from the training recordings and predicts all currently held keys.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 6",
            deep, ["encoder","keyboard-classes","bce"])
        add("mlp",
            "An MLP (multilayer perceptron) uses dense layers on a fixed-size numerical feature vector rather than processing raw pixels directly.",
            "h₁ = activation(W₁x + b₁); p = sigmoid(W₂h₁ + b₂)",
            "x is the detector feature vector, W and b are learned parameters; outputs can be independently active.",
            "With 15 detection slots and C observed classes, the detector vector has 15×(C+6) inputs; YOLOPv2 adds 15 road-boundary values.",
            "Fast dense inference does not eliminate detector cost; missing road geometry or unstable box ordering limits accuracy.",
            "GameAINet freezes YOLO, caches extracted features and trains a small MLP on observed classes and held-key labels.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 6",
            deep, ["detector","preprocessing","bce"])
        add("detector",
            "An object detector localizes instances and assigns categories, usually returning bounding boxes and confidence scores.",
            "box = (center_x, center_y, width, height, confidence, class)",
            "Position and size can be normalized to [0,1] relative to frame dimensions; confidence is model dependent.",
            "A frame with 18 cars is truncated to the top 15 detections by confidence in the GameAINet MLP feature contract.",
            "Detection confidence is not a calibrated probability. Traffic-object boxes alone cannot encode road curvature.",
            "The MLP preprocesses up to 15 confidence-sorted boxes; YOLOPv2 adds five road cross-sections; detector weights remain frozen.",
            "Ultralytics, Object Detection documentation",
            yolo, ["confidence","segmentation","iou"])
        add("confidence",
            "Detector confidence is a model-specific score used to filter candidate detections; it is not necessarily a calibrated probability of correctness.",
            "keep detection if score ≥ τ",
            "score and τ are dimensionless values in [0,1]; postprocessing may additionally use NMS.",
            "With τ=0.25, a score of 0.20 is discarded while a score of 0.80 is retained.",
            "A high threshold misses small/occluded objects; a low threshold admits noisy boxes and changes MLP inputs.",
            "GameAINet's YOLO preprocessing exposes minimum confidence separately from the keyboard prediction threshold.",
            "Ultralytics, Object Detection documentation",
            yolo, ["detector","threshold","iou"])
        add("balancing",
            "Dataset balancing changes how often frequently occurring versus rare control states appear during training.",
            "effective sampling weight(class) ∝ 1 / observed frequency(class)",
            "This is a common conceptual strategy, not GameAINet's precise sampler. Multilabel frames belong to several key classes.",
            "If forward is held in 90% of frames and left in 10%, naive sampling mostly teaches forward.",
            "Over-balancing can misrepresent real driving frequencies and yield excessive rare actions; preserve an untouched evaluation distribution.",
            "GameAINet limits common held-key and no-key cases using counts from the selected frequent keys; its selected validation frames remain fixed.",
            "He and Garcia (2009), Learning from Imbalanced Data, IEEE TKDE",
            "https://doi.org/10.1109/TKDE.2008.239", ["distribution","balanced-accuracy","f1"])
        add("keyboard-classes",
            "A keyboard-state classifier uses independent binary labels for each tracked physical key, allowing simultaneous keypresses.",
            "y ∈ {0,1}ᴷ",
            "K is the number of tracked keys; yₖ=1 means key k is held, not just newly pressed.",
            "For classes [forward, left, brake], holding forward and left gives [1,1,0].",
            "Class order is part of the checkpoint contract. A changed class vocabulary can break inference even if dimensions accidentally match.",
            "Only observed selected classes become MLP outputs; Advanced Vision checkpoints retain their saved vocabulary when resuming.",
            "PyTorch, BCEWithLogitsLoss documentation",
            "https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html", ["bce","threshold","recorded-controls"])
        add("checkpoint",
            "A checkpoint persists model parameters and metadata so inference or training can resume from a chosen state.",
            "best = argmin_epoch(validation loss)",
            "This simplified rule applies when 'best' is determined by validation loss; the actual selection metric can differ per trainer.",
            "After ten epochs, best.pt may represent epoch seven while latest.pt represents epoch ten.",
            "Resuming can require matching model architecture, class vocabulary and optimizer state; initializing weights is not equivalent to resuming.",
            "The app distinguishes best/latest checkpoints and new-run initialization from continuing existing training.",
            "PyTorch, Saving and Loading Models",
            "https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html", ["epochs","initialization","gap"])
        add("loss",
            "Loss is the scalar training objective optimized by gradient updates; different models can combine different loss components.",
            "L_total = Σⱼ λⱼ Lⱼ",
            "λⱼ are component weights. Scales and reductions determine which components dominate.",
            "With keyboard BCE=0.2 weighted ×100 and mouse loss=0.1 weighted ×500, the two contributions are 20 and 50.",
            "A falling objective does not guarantee better driving. Different objective scales must not be used to rank model families.",
            "Advanced Vision jointly weights keyboard and mouse losses; MLP uses weighted BCE. Compare shared evaluation metrics instead.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 8",
            deep, ["mse","bce","ce","standardized-evaluation"])
        add("gap",
            "The generalization gap compares validation and training performance measured with compatible definitions.",
            "gap = L_validation − L_training",
            "Both losses must use the same objective and aggregation; positive gap often suggests worse generalization.",
            "Train loss 0.12 and validation loss 0.20 give gap +0.08.",
            "Data augmentation, dropout and unbalanced subsets can make train/validation losses differ for reasons other than overfitting.",
            "The app displays learning curves and gap diagnostics. A chronological validation split may be easier or harder than unseen games.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 5",
            deep, ["loss","checkpoint","standardized-evaluation"])
        add("standardized-evaluation",
            "Standardized evaluation assesses different model families on identical frozen examples with shared output definitions and metric reductions.",
            "score(model) = metric(predictions, common ground truth)",
            "The same classes, thresholds, missing-class rules and validation frames must be used for fair comparison.",
            "Compare a recurrent vision model and MLP on the same frames using key F1 and inference latency, not their different loss scales.",
            "Macro and micro reductions answer different questions; live driving introduces additional distribution shift.",
            "GameAINet's existing notes explicitly say common cross-model evaluation results are not yet available; this lesson does not imply they are.",
            "scikit-learn, Model evaluation documentation",
            metrics, ["f1","balanced-accuracy","latency"])
        add("f1",
            "F1 is the harmonic mean of precision and recall. For multilabel keyboard predictions it can be aggregated per key or across all decisions.",
            "F1 = 2PR / (P + R) = 2TP / (2TP + FP + FN)",
            "TP=true positives, FP=false positives, FN=false negatives; P=precision and R=recall.",
            "TP=8, FP=2, FN=2 gives P=0.8, R=0.8 and F1=0.8.",
            "Micro F1 pools all key decisions and favors frequent keys; macro F1 averages class F1 and highlights rare keys. Empty-class convention must be explicit.",
            "Use identical labels and thresholds when comparing Simple Vision, YOLO+MLP and Advanced Vision; shared evaluation is not yet a completed leaderboard.",
            "scikit-learn, Precision, recall and F-measures",
            metrics, ["precision","recall","standardized-evaluation"])
        add("precision",
            "Precision answers: among actions predicted active, what fraction was actually active?",
            "precision = TP / (TP + FP)",
            "TP and FP are counted for a chosen key or pooled according to an explicitly chosen reduction.",
            "The model predicts left ten times; eight are correct, so left precision is 8/10=0.8.",
            "Very conservative predictions can achieve high precision while missing many necessary actions; undefined denominators need a rule.",
            "The value must be computed from aligned keyboard predictions and recorded held states, not detector box confidence.",
            "scikit-learn, Precision, recall and F-measures",
            metrics, ["recall","f1","threshold"])
        add("recall",
            "Recall answers: among genuinely active actions, what fraction did the model detect?",
            "recall = TP / (TP + FN)",
            "TP=true positives and FN=false negatives for a chosen class/reduction.",
            "Left is held in twelve ground-truth frames and detected in nine, giving recall 9/12=0.75.",
            "Lower thresholds increase recall but can also create false positive keypresses.",
            "Use time-aligned held states, and distinguish macro per-key from micro pooled recall.",
            "scikit-learn, Precision, recall and F-measures",
            metrics, ["precision","f1","threshold"])
        add("accuracy",
            "Accuracy can mean fraction of correct binary key decisions or exact-match accuracy, where every key in the frame must be correct.",
            "exact match = (1/N) Σᵢ 𝟙[ŷᵢ = yᵢ]",
            "N is number of frames; yᵢ and ŷᵢ are complete binary vectors, so a single wrong bit fails exact match.",
            "For three frames with key vectors correctly matched on two, exact-match accuracy is 2/3.",
            "Ordinary bitwise accuracy can be inflated by the many keys not pressed; exact match is stricter.",
            "Do not interpret the trainer's displayed accuracy as exact-match without checking that trainer's aggregation.",
            "scikit-learn, Accuracy and subset accuracy",
            metrics, ["balanced-accuracy","f1","keyboard-classes"])
        add("balanced-accuracy",
            "Balanced accuracy averages sensitivity over classes; binary balanced accuracy averages positive recall and negative recall.",
            "BA = (TPR + TNR) / 2",
            "TPR=TP/(TP+FN) and TNR=TN/(TN+FP); both denominators require explicit conventions.",
            "If forward is present 90% of the time, an always-forward predictor has 90% ordinary accuracy but BA=0.5.",
            "For multilabel outputs, compute an agreed per-key BA then macro-average; this extension must be stated.",
            "Useful for rare driving keys, but class-absent validation subsets need special handling.",
            "scikit-learn, Balanced accuracy score",
            "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html", ["balancing","accuracy","distribution"])
        add("frequency-mae",
            "Action frequency MAE compares how often each key is predicted active versus actually active over the same evaluation frames.",
            "frequency MAE = (1/K) Σₖ |f̂ₖ − fₖ|",
            "K is number of keys; f values are active-frame fractions in [0,1]; multiply by 100 for percentage-point units.",
            "A key active in 30% of frames but predicted active in 50% contributes 0.20 absolute frequency error.",
            "Matching frequencies does not mean matching timing: a model can press the right number of times at entirely wrong moments.",
            "It is a supplementary distribution diagnostic, not a substitute for F1 or live driving.",
            "scikit-learn, Mean absolute error",
            "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html", ["distribution","f1"])
        add("latency",
            "Latency is elapsed time to complete a specified operation; throughput is completed operations per second. They are related but not identical.",
            "ideal serial FPS = 1000 / latency_ms",
            "The formula assumes sequential non-overlapping steps, steady state and latency expressed in milliseconds.",
            "At 40 ms per complete screenshot-to-decision operation, the serial upper bound is 25 FPS.",
            "Batching and pipelines can increase throughput without reducing single-item latency. Include screen capture and preprocessing in end-to-end play measurements.",
            "The training view's batch-1 forward latency excludes capture, decoding and input injection; Play reports full processing latency and observed FPS separately.",
            "PyTorch, Performance Tuning Guide",
            "https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html", ["fps","cache","prefetch"])
        add("fps",
            "Frames per second measures sampling or processing frequency. Recording FPS and inference FPS describe different pipelines.",
            "FPS = processed_frames / elapsed_seconds",
            "Elapsed seconds use wall-clock time; processing FPS can differ from actual sustained capture cadence.",
            "Five screenshots in one second mean 5 capture FPS even if the model could process 30 frames per second.",
            "High capture FPS increases data volume and compute; unlimited inference cannot exceed the slowest pipeline stage.",
            "The app can run inference immediately on the next available frame while recording retains its configured rate; Play displays actual and processing FPS.",
            "PyTorch, Performance Tuning Guide",
            "https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html", ["latency","resolution","capture-source"])
        add("ocr",
            "Optical character recognition converts pixels depicting text into machine-readable symbols, such as a vehicle's speedometer digits.",
            "speed = parse(OCR(crop(frame)))",
            "The recognized string and numeric speed are not guaranteed correct; confidence or plausibility validation may be required.",
            "An OCR output of 'O8' instead of '08' can corrupt speed unless corrected by explicit parsing rules.",
            "Stylized digits, motion blur and poor contrast can cause recognition errors; validate the result before using it for control.",
            "GameAINet extracts a configured HUD region and uses speed OCR for driving assistance; OCR quality depends on crop, colors and preprocessing.",
            "PaddleOCR documentation",
            "https://www.paddleocr.ai/latest/en/index.html", ["driving-assistance","preprocessing"])
        add("cache",
            "Dataset caching retains decoded images or derived features so subsequent epochs avoid repeated expensive work.",
            "hit rate = cache hits / requested items",
            "A hit avoids a cache miss; RAM budget, eviction policy and whether features are safe to reuse determine actual benefit.",
            "If 800 of 1,000 image requests hit the cache, the hit rate is 80%.",
            "An oversized cache risks memory pressure, and caching augmented features can accidentally freeze random transformations.",
            "Advanced Vision exposes separate total and validation cache memory budgets; YOLO+MLP caches preprocessed detector features.",
            "PyTorch documentation, Data Loading",
            "https://docs.pytorch.org/docs/stable/data.html", ["prefetch","augmentation","latency"])
        add("future",
            "Future-frame prediction is an auxiliary training task that tries to predict what the visual scene will look like at later time steps.",
            "L_future = (1/N) Σ |predicted RGB − target RGB|",
            "N counts compared scalar color values; normalization and number of horizons affect magnitude.",
            "A predicted image of a road curve is compared with the recorded future image at the configured horizon.",
            "Averaged predictions may blur, and visually plausible frames do not necessarily imply good keyboard control.",
            "Advanced Vision can train on video-only sessions using valid future image targets; the loss and visualization are separate from action quality.",
            "Goodfellow, Bengio and Courville (2016), Deep Learning, Chapter 12",
            deep, ["mse","loss","advanced"])
        add("threshold",
            "A decision threshold converts a continuous model output probability into a binary action.",
            "predict held if p ≥ τ",
            "p is model output in [0,1]; τ is the selected threshold, not the detector's confidence filter.",
            "At τ=0.75, a left-key probability 0.70 does not activate the key; 0.82 does.",
            "Larger thresholds typically reduce false positives but increase missed controls; calibration is model dependent.",
            "GameAINet's Play view exposes a keyboard confidence threshold separate from detector confidence.",
            "scikit-learn, Precision-recall tradeoffs",
            metrics, ["precision","recall","confidence"])
        add("distribution",
            "Keyboard state distribution summarizes how frequently each key or complete key combination occurs.",
            "fₖ = (1/N) Σᵢ yᵢₖ",
            "N is number of frames, yᵢₖ is 1 when key k is held in frame i; fₖ is a proportion.",
            "If brake is held in 12 of 100 frames, its empirical frequency is 12%.",
            "Rare keys may be poorly learned; matching marginal frequencies does not establish correct timing or combinations.",
            "Use recorded held states to interpret balancing and prediction frequency diagnostics.",
            "He and Garcia (2009), Learning from Imbalanced Data",
            "https://doi.org/10.1109/TKDE.2008.239", ["balancing","frequency-mae"])
        add("preprocessing",
            "Feature preprocessing converts raw captured data into the normalized representation expected by the model.",
            "x_normalized = (x − μ) / σ",
            "μ and σ are mean and nonzero standard deviation for standardization; not all GameAINet inputs use this transform.",
            "A box centered at x=320 in a width-640 frame is encoded as normalized center_x=0.5.",
            "Training/playback must use identical transforms and class ordering; statistics calculated on validation data can cause leakage.",
            "The YOLO+MLP pipeline serializes normalized box geometry, observed class vocabulary and missing-slot flags.",
            "scikit-learn, Preprocessing data",
            "https://scikit-learn.org/stable/modules/preprocessing.html", ["mlp","detector","resolution"])
        add("resolution",
            "Image resolution is the pixel width and height of a captured or model input image, independent of its aspect ratio.",
            "pixel count = width × height",
            "Dimensions are in pixels; processing cost may grow with the number of pixels, depending on architecture.",
            "Doubling both 320×180 dimensions to 640×360 quadruples the pixel count.",
            "Higher resolution may preserve small traffic signs but costs memory and processing time. Incorrect resizing can distort objects.",
            "Crop framing and saved output resolution are separate GameAINet recording controls.",
            "Apple Developer, ScreenCaptureKit",
            "https://developer.apple.com/documentation/screencapturekit", ["capture-source","fps","encoder"])
        add("segmentation",
            "Semantic segmentation assigns a semantic class to each pixel. This preserves road shape that ordinary object boxes cannot express.",
            "mask(x,y) ∈ {road, background, lane, …}",
            "Each pixel receives a class; binary road masks are a special case. Mask coordinates align to image geometry.",
            "At five image heights, find the leftmost and rightmost drivable road pixels to create compact road-boundary features.",
            "Coarse sampling can miss islands, occlusions and curves between rows; noisy masks can create false road boundaries.",
            "YOLOPv2 provides a drivable-area mask used to generate five road cross-sections; lane-marking regions are approximated as boxes.",
            "Ultralytics, Segmentation documentation",
            "https://docs.ultralytics.com/tasks/segment/", ["detector","iou","mlp"])
        add("iou",
            "Intersection over Union (IoU) measures overlap between a predicted region and a reference region.",
            "IoU = area(A ∩ B) / area(A ∪ B)",
            "A and B are boxes or pixel masks; empty union requires an explicit convention.",
            "If two boxes overlap over 30 square pixels and their union covers 60, IoU=0.5.",
            "IoU tests geometric agreement, not whether an object class is correct; box IoU can hide lane-shape errors.",
            "Useful to understand detector evaluation and NMS, although GameAINet does not train its selected detector during MLP learning.",
            "Ultralytics, Object Detection documentation",
            yolo, ["detector","segmentation","confidence"])
        add("bce",
            "Binary cross-entropy (BCE) trains independent binary targets, which is appropriate for multiple simultaneous keyboard keys.",
            "BCE = −[y ln(p) + (1−y) ln(1−p)]",
            "y∈{0,1} and p∈(0,1); the displayed expression is for one binary label before weights and reduction.",
            "When y=1 and p=0.9, BCE is about 0.105; for p=0.1 it is about 2.303.",
            "Use logits-based implementation for numerical stability; positive-class weights alter the effective objective.",
            "The MLP uses positive-weighted BCE for independent held-key predictions.",
            "PyTorch, BCEWithLogitsLoss",
            "https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html", ["ce","keyboard-classes","mlp"])
        add("ce",
            "Categorical cross-entropy scores one choice among mutually exclusive classes, unlike BCE for simultaneously held keys.",
            "CE = −Σ꜀ y꜀ ln(p꜀)",
            "c indexes classes; y is one-hot or a probability distribution and p is a normalized categorical distribution.",
            "If the correct class has predicted probability 0.8, categorical CE is approximately 0.223.",
            "Applying a single softmax to independent keyboard keys would incorrectly prohibit simultaneous left and accelerate.",
            "GameAINet's multilabel key outputs generally use binary targets; categorical CE is taught for comparison, not asserted as their objective.",
            "PyTorch, CrossEntropyLoss",
            "https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html", ["bce","loss","keyboard-classes"])
        return lessons
    }()
}

/// Shared, offline lesson layout. The text is intentionally data-driven so the registry and
/// completeness check cover every topic without dozens of one-off placeholder views.
struct EducationReferenceLesson: View {
    let topic: EducationTopic
    let lesson: EducationLesson
    var body: some View {
        Group {
            section("Definition", lesson.definition)
            Text("Mathematical formulation").font(.title2.bold())
            Text(lesson.equation).font(.title3.monospaced()).textSelection(.enabled)
            Text(lesson.symbols)
            section("Worked example", lesson.example)
            EducationInteractiveFigure(topicID: topic.id)
            section("Tradeoffs and limitations", lesson.tradeoffs)
            section("In GameAINet", lesson.gameAINet)
            if let notes = EducationTopic.notes[topic.id], !notes.isEmpty {
                Text("Implementation notes").font(.title2.bold())
                ForEach(notes, id: \.self) { Text("• " + $0) }
            }
            Text("Further reading").font(.title2.bold())
            if let address = URL(string: lesson.url) {
                Link(lesson.reference, destination: address)
                    .accessibilityHint("Opens the reference in a web browser")
            }
            if lesson.url == "https://www.deeplearningbook.org/" {
                Link("Buy Deep Learning (2016) — MIT Press", destination: URL(string: "https://mitpress.mit.edu/9780262035613/deep-learning/")!)
            }
            if topic.id == "driving-assistance" {
                Link("Buy Reinforcement Learning: An Introduction (2018) — MIT Press", destination: URL(string: "https://mitpress.mit.edu/9780262039246/reinforcement-learning/")!)
            }
            if !lesson.related.isEmpty {
                Text("Related topics").font(.title2.bold())
                EducationRelatedTopics(ids: lesson.related)
            }
        }
        .textSelection(.enabled)
    }

    private func section(_ title: String, _ body: String) -> some View {
        Group {
            Text(title).font(.title2.bold())
            Text(body)
        }
    }
}

private struct EducationRelatedTopics: View {
    let ids: [String]
    @State private var selected: EducationTopic?
    var body: some View {
        HStack(spacing: 8) {
            ForEach(ids, id: \.self) { id in
                Button(EducationTopic.find(id).title) {
                    selected = EducationTopic.find(id)
                }.buttonStyle(.bordered)
            }
        }
        .sheet(item: $selected) { EducationSheet(topic: $0) }
    }
}


/// Synthetic, self-contained exploration; no connection to real training settings.
private struct EducationInteractiveFigure: View {
    let topicID: String
    var body: some View {
        Group {
            if topicID == "segmentation" {
#if os(macOS)
                EducationSegmentationExperiment()
#else
                Text("Interactive image experiment is not yet available on iOS.").foregroundStyle(.secondary)
#endif
            } else if topicID == "augmentation" {
#if os(macOS)
                EducationAugmentationExperiment()
#else
                Text("Interactive image experiment is not yet available on iOS.").foregroundStyle(.secondary)
#endif
            } else if ["f1", "precision", "recall", "accuracy", "balanced-accuracy", "threshold", "frequency-mae", "distribution"].contains(topicID) {
                ClassificationExperiment()
            } else if ["bce", "ce"].contains(topicID) {
                ProbabilityLossExperiment()
            } else if ["epochs", "gap", "quality", "checkpoint", "loss"].contains(topicID) {
                LearningCurveExperiment()
            } else if ["iou", "detector", "confidence"].contains(topicID) {
                BoxOverlapExperiment()
            } else if ["batch-size", "gradient-accumulation", "dropout", "gru", "tbptt", "latency", "fps", "resolution", "cache", "balancing", "initialization", "mlp"].contains(topicID) {
                EducationParameterExperiment(topicID: topicID)
            }
#if os(macOS)
            if topicID == "resolution" { EducationResolutionPreview() }
#endif
            if topicID == "accuracy" || topicID == "balanced-accuracy" { EducationImbalancePreview() }
            if topicID == "fps" { EducationFPSPreview() }
        }
    }
}

private struct ClassificationExperiment: View {
    @State private var threshold = 0.5
    // Twenty positive and twenty negative examples, deliberately synthetic.
    private var examples: [(Double, Bool)] {
        (0..<40).map { index in
            let positive = index < 20
            let score = positive
                ? Double(9 + ((index * 13) % 12)) / 22
                : Double(1 + ((index * 7) % 14)) / 22
            return (score, positive)
        }
    }
    private var counts: (tp: Int, fp: Int, tn: Int, fn: Int) {
        var tp = 0, fp = 0, tn = 0, fn = 0
        for (score, label) in examples {
            if score >= threshold {
                if label { tp += 1 } else { fp += 1 }
            } else {
                if label { fn += 1 } else { tn += 1 }
            }
        }
        return (tp, fp, tn, fn)
    }
    private var precision: Double {
        let c = counts
        return c.tp + c.fp == 0 ? 0 : Double(c.tp) / Double(c.tp + c.fp)
    }
    private var recall: Double {
        let c = counts
        return c.tp + c.fn == 0 ? 0 : Double(c.tp) / Double(c.tp + c.fn)
    }
    private var f1: Double { precision + recall == 0 ? 0 : 2 * precision * recall / (precision + recall) }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Interactive example · synthetic keyboard decisions").font(.headline)
            Slider(value: $threshold, in: 0.05...0.95, step: 0.05) {
                Text("Prediction threshold")
            }
            Text("Threshold: \(threshold.formatted(.number.precision(.fractionLength(2)))) · TP \(counts.tp) · FP \(counts.fp) · TN \(counts.tn) · FN \(counts.fn)")
                .monospacedDigit()
            HStack {
                Text("Precision \(precision.formatted(.percent.precision(.fractionLength(0))))")
                Text("Recall \(recall.formatted(.percent.precision(.fractionLength(0))))")
                Text("F1 \(f1.formatted(.number.precision(.fractionLength(2))))")
            }
            Chart {
                BarMark(x: .value("Outcome", "TP"), y: .value("Count", counts.tp))
                BarMark(x: .value("Outcome", "FP"), y: .value("Count", counts.fp))
                BarMark(x: .value("Outcome", "TN"), y: .value("Count", counts.tn))
                BarMark(x: .value("Outcome", "FN"), y: .value("Count", counts.fn))
            }
            .chartYAxisLabel("Frames")
            .frame(height: 180)
            Text("Moving the threshold changes the confusion matrix. These are illustrative scores, not predictions from a trained GameAINet model.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

private struct ProbabilityLossExperiment: View {
    @State private var correctProbability = 0.8
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Interactive example · synthetic correct-label probability").font(.headline)
            Slider(value: $correctProbability, in: 0.01...0.99, step: 0.01) {
                Text("Probability assigned to correct target")
            }
            Text("p = \(correctProbability.formatted(.number.precision(.fractionLength(2)))) · loss = \((-log(correctProbability)).formatted(.number.precision(.fractionLength(3)))) nats")
            Chart {
                ForEach(1...99, id: \.self) { i in
                    let p = Double(i) / 100
                    LineMark(x: .value("Probability", p), y: .value("Negative log loss", -log(p)))
                }
                PointMark(x: .value("Probability", correctProbability), y: .value("Negative log loss", -log(correctProbability)))
                    .symbolSize(100)
                    .foregroundStyle(.orange)
            }
            .chartXAxisLabel("Probability assigned to the correct class")
            .chartYAxisLabel("Loss (nats)")
            .frame(height: 200)
            Text("For a positive binary label or a categorical one-hot target, negative log probability gives the single-example contribution. Real training may apply weights and reductions.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

private struct LearningCurveExperiment: View {
    @State private var complexity = 0.5
    private func train(_ epoch: Double) -> Double { 0.9 * exp(-epoch / 5) + 0.08 }
    private func validation(_ epoch: Double) -> Double {
        train(epoch) + 0.025 + complexity * 0.013 * max(0, epoch - 6)
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Interactive example · synthetic learning curves").font(.headline)
            Slider(value: $complexity, in: 0...1, step: 0.05) {
                Text("Illustrative overfitting strength")
            }
            Text("Overfitting strength: \(complexity.formatted(.number.precision(.fractionLength(2))))")
            Chart {
                ForEach(1...20, id: \.self) { epoch in
                    LineMark(x: .value("Epoch", epoch), y: .value("Loss", train(Double(epoch))))
                        .foregroundStyle(by: .value("Dataset", "Training"))
                    LineMark(x: .value("Epoch", epoch), y: .value("Loss", validation(Double(epoch))))
                        .foregroundStyle(by: .value("Dataset", "Validation"))
                }
            }
            .chartXAxisLabel("Epoch")
            .chartYAxisLabel("Loss (arbitrary units)")
            .frame(height: 210)
            Text("A decreasing training curve can accompany an increasing validation loss. Curves are illustrative, not recordings or forecasts.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

private struct BoxOverlapExperiment: View {
    @State private var offset = 0.2
    private var overlap: Double {
        let width = max(0, 0.5 - offset)
        let intersection = width * 0.5
        let union = 0.25 + 0.25 - intersection
        return intersection / union
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Interactive example · synthetic detection boxes").font(.headline)
            Slider(value: $offset, in: 0...0.7, step: 0.01) {
                Text("Horizontal box displacement")
            }
            Text("IoU: \(overlap.formatted(.number.precision(.fractionLength(3))))")
            GeometryReader { proxy in
                let side = min(proxy.size.width, 360.0)
                ZStack(alignment: .topLeading) {
                    Rectangle().fill(.secondary.opacity(0.06))
                    Rectangle().stroke(.blue, lineWidth: 3)
                        .frame(width: side * 0.5, height: side * 0.5)
                        .offset(x: side * 0.1, y: 30)
                    Rectangle().stroke(.orange, lineWidth: 3)
                        .frame(width: side * 0.5, height: side * 0.5)
                        .offset(x: side * (0.1 + offset), y: 30)
                }
                .frame(width: side, height: 210, alignment: .topLeading)
                .accessibilityLabel("Two overlapping square boxes; intersection over union is \(overlap.formatted(.number.precision(.fractionLength(3))))")
            }
            .frame(height: 210)
            Text("Equal-size boxes move horizontally. The overlap score measures geometry only; confidence and object class are separate.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}


/// Independent mathematical toy models; none reads or changes experiment settings.
private struct EducationParameterExperiment: View {
    let topicID: String
    @State private var fraction = 0.5
    private var parameter: Int { Int((fraction * 15).rounded()) + 1 }
    private var label: String {
        switch topicID {
        case "batch-size": return "Examples per batch"
        case "gradient-accumulation": return "Microbatches per update"
        case "dropout": return "Mask probability"
        case "gru": return "Previous-state retention gate"
        case "tbptt": return "Gradient window (frames)"
        case "latency", "fps": return "Serial processing time (ms)"
        case "resolution": return "Square image width (pixels)"
        case "cache": return "Cached fraction"
        case "balancing": return "Retained common examples"
        case "initialization": return "Fan-in"
        default: return "Hidden layer width"
        }
    }
    private var setting: Double {
        switch topicID {
        case "dropout": return fraction * 0.9
        case "gru", "cache": return fraction
        case "latency", "fps": return 10 + 190 * fraction
        case "resolution": return Double(parameter * 64)
        case "balancing": return Double(parameter * 50)
        case "initialization", "mlp": return Double(parameter * 16)
        default: return Double(parameter)
        }
    }
    private var description: String {
        switch topicID {
        case "batch-size": return "For 128 independent samples, this shows the number of minibatches, including a partial final batch."
        case "gradient-accumulation": return "For 64 microbatches, this shows optimizer updates assuming a final partial accumulation is flushed."
        case "dropout": return "Expected retained and masked activations out of 100. Actual random masks vary."
        case "gru": return "A scalar GRU illustration with candidate state 1, initial state 0 and a fixed update gate. Real gates and candidates vary."
        case "tbptt": return "Gradient contributions are permitted within the selected window only. Forward state can persist beyond it."
        case "latency", "fps": return "Ideal serial throughput, assuming no overlap or additional overhead."
        case "resolution": return "RGB float32 input storage alone, excluding activations and model weights."
        case "cache": return "Idealized repeated requests over 100 equally likely items; cached items always hit."
        case "balancing": return "Synthetic dataset with 800 common and 100 rare examples before subsampling. Rare examples are preserved."
        case "initialization": return "He initialization target standard deviation for independent ReLU weights: sqrt(2 / fan-in)."
        default: return "Parameter count for a toy dense network with 32 inputs, one hidden layer and four outputs, including biases."
        }
    }
    private var result: String {
        switch topicID {
        case "batch-size": return "\(Int(ceil(128 / setting))) minibatches"
        case "gradient-accumulation": return "\(Int(ceil(64 / setting))) updates"
        case "dropout": return "\(Int((100 * (1-setting)).rounded())) expected retained activations"
        case "gru": return "State after 8 steps: \((1-pow(setting,8)).formatted(.number.precision(.fractionLength(3))))"
        case "tbptt": return "\(Int(setting)) differentiable recurrent steps"
        case "latency", "fps": return "\((1000/setting).formatted(.number.precision(.fractionLength(1)))) FPS"
        case "resolution": return "\((setting*setting*12/1048576).formatted(.number.precision(.fractionLength(2)))) MiB per image"
        case "cache": return "\(setting.formatted(.percent.precision(.fractionLength(0)))) expected hit rate"
        case "balancing": return "\((100/(100+setting)).formatted(.percent.precision(.fractionLength(1)))) rare examples after sampling"
        case "initialization": return "σ = \(sqrt(2/setting).formatted(.number.precision(.fractionLength(3))))"
        default: return "\(Int(37*setting+4)) trainable parameters"
        }
    }
    private var bars: [(String, Double)] {
        switch topicID {
        case "dropout": return [("Retained",100*(1-setting)),("Masked",100*setting)]
        case "cache": return [("Hits",100*setting),("Misses",100*(1-setting))]
        case "balancing": return [("Common before",800),("Common after",setting),("Rare",100)]
        case "tbptt": return [("Gradient window",setting),("Outside window",16-setting)]
        case "batch-size": return [("Batch size",setting),("Batches",ceil(128/setting))]
        case "gradient-accumulation": return [("Accumulation",setting),("Updates",ceil(64/setting))]
        case "resolution": return [("Selected",setting*setting*12/1048576),("1024² reference",12)]
        case "mlp": return [("Input → hidden",33*setting),("Hidden → output",4*setting+4)]
        default: return []
        }
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Interactive example · synthetic").font(.headline)
            Slider(value: $fraction, in: 0...1, step: 0.01) { Text(label) }
            Text("\(label): \(setting.formatted(.number.precision(.fractionLength(0...2))))")
            Text(result).font(.title3.monospacedDigit())
            if topicID == "gru" {
                Chart(0...16, id: \.self) { t in
                    LineMark(x: .value("Step", t), y: .value("State", t == 0 ? 0 : 1-pow(setting,Double(t))))
                }.chartYScale(domain: 0...1).chartXAxisLabel("Recurrent step").frame(height: 180)
            } else if topicID == "latency" || topicID == "fps" || topicID == "initialization" {
                Chart {
                    ForEach(1...16, id: \.self) { i in
                        let x = topicID == "initialization" ? Double(i*16) : 10+190*Double(i-1)/15
                        LineMark(x: .value(label,x), y: .value("Result",topicID == "initialization" ? sqrt(2/x) : 1000/x))
                    }
                    PointMark(x: .value(label,setting), y: .value("Result",topicID == "initialization" ? sqrt(2/setting) : 1000/setting))
                        .foregroundStyle(.orange).symbolSize(80)
                }.chartXAxisLabel(label).chartYAxisLabel(topicID == "initialization" ? "Standard deviation" : "FPS").frame(height: 180)
            } else {
                Chart {
                    ForEach(bars.indices, id: \.self) { i in
                        BarMark(x: .value("Category",bars[i].0), y: .value("Value",bars[i].1))
                    }
                }.frame(height: 180)
            }
            Text(description).font(.caption).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .contain)
    }
}


#if os(macOS)
private struct EducationAugmentationExperiment: View {
    private struct Parameters {
        var brightness = 0.0, contrast = 1.0, saturation = 1.0, hue = 0.0
        var rotation = 0.0, x = 0.0, y = 0.0, zoom = 1.0
        var blur = 0.0, noise = 0.0, erase = 0.0, perspective = 0.0
        var flip = false, gray = false
    }
    @State private var p = Parameters()
    @State private var frames: [URL] = []
    @State private var index = 0
    @State private var source: NSImage?
    @State private var status = "Choose a recorded frame."
    private static let context = CIContext()
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Interactive image augmentation").font(.title2.bold())
            HStack {
                Button("Choose frame…") { choose() }
                Button("Previous") { select(index-1) }.disabled(index <= 0)
                Button("Next") { select(index+1) }.disabled(index+1 >= frames.count)
                Spacer()
                Button("Randomize") { randomize() }
                Button("Reset") { p = Parameters() }
            }
            Text(status).font(.caption).foregroundStyle(.secondary)
            if let source {
                HStack(alignment: .top) {
                    preview("Original", source)
                    preview("Augmented", transformed(source) ?? source)
                }
            }
            HStack(alignment: .top, spacing: 20) {
                VStack {
                    control("Brightness", $p.brightness, -0.5...0.5)
                    control("Contrast", $p.contrast, 0.5...2)
                    control("Saturation", $p.saturation, 0...2)
                    control("Hue (degrees)", $p.hue, -180...180)
                    control("Gaussian blur (px)", $p.blur, 0...10)
                    control("Noise strength", $p.noise, 0...0.3)
                    Toggle("Grayscale", isOn: $p.gray)
                }
                VStack {
                    control("Rotation (degrees)", $p.rotation, -30...30)
                    control("Horizontal shift", $p.x, -0.25...0.25)
                    control("Vertical shift", $p.y, -0.25...0.25)
                    control("Zoom", $p.zoom, 0.5...2)
                    control("Erasing (side fraction)", $p.erase, 0...0.6)
                    control("Perspective", $p.perspective, -0.25...0.25)
                    Toggle("Horizontal flip", isOn: $p.flip)
                }
            }
            Text("Illustrative transformations, not the training pipeline. Geometric transformations may require corresponding action-label or bounding-box changes. In particular, horizontal flipping requires swapping left and right controls. Erasing uses a fixed central patch; noise uses a fixed pseudorandom pattern for stable slider comparisons.").font(.caption).foregroundStyle(.secondary)
        }.task { discover() }
    }
    private func control(_ label: String, _ value: Binding<Double>, _ range: ClosedRange<Double>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                Spacer()
                Text(value.wrappedValue.formatted(.number.precision(.fractionLength(2)))).monospacedDigit()
            }.font(.caption)
            Slider(value: value, in: range) { Text(label) }
        }
    }
    private func preview(_ label: String, _ image: NSImage) -> some View {
        VStack {
            Text(label).font(.headline)
            Image(nsImage: image).resizable().aspectRatio(contentMode: .fit)
                .frame(maxWidth: .infinity, maxHeight: 300)
                .background(Color.black)
        }.frame(maxWidth: .infinity)
    }
    private func discover() {
        let defaults = UserDefaults.standard
        let paths = defaults.stringArray(forKey: "GameAINet.folderProject.recents") ?? []
        let active = defaults.string(forKey: "GameAINet.folderProject.active") ?? ""
        let root = defaults.string(forKey: "GameAINet.folderProject.root") ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("GameAINet/Projects").path
        let candidates = paths + [URL(fileURLWithPath: root).appendingPathComponent("Slowedet").path]
        let ordered = candidates.filter { URL(fileURLWithPath: $0).lastPathComponent.lowercased() == "slowedet" } + [active]
        for path in ordered where !path.isEmpty {
            let folder = URL(fileURLWithPath: path).appendingPathComponent("recordings")
            guard let files = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]) else { continue }
            var sessions: [URL: [URL]] = [:]
            for case let url as URL in files {
                let parent = url.deletingLastPathComponent()
                guard parent.lastPathComponent == "frames",
                      ["jpg","jpeg","png","heic","webp"].contains(url.pathExtension.lowercased()),
                      (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { continue }
                sessions[parent, default: []].append(url)
            }
            let found = sessions.keys.shuffled().prefix(100).compactMap { key -> URL? in
                let ordered = sessions[key]!.sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
                let trim = ordered.count / 5
                return ordered[trim..<(ordered.count-trim)].randomElement()
            }
            if !found.isEmpty {
                frames = found
                select(0)
                return
            }
        }
        status = "No recorded frames found automatically. Choose a local image."
    }
    private func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK {
            frames = panel.urls
            select(0)
        }
    }
    private func select(_ i: Int) {
        guard frames.indices.contains(i) else { return }
        index = i
        source = NSImage(contentsOf: frames[i])
        status = "\(i+1)/\(frames.count) · \(frames[i].lastPathComponent)"
        if source == nil { status += " — unable to decode image" }
    }
    private func randomize() {
        p.brightness = .random(in: -0.25...0.25)
        p.contrast = .random(in: 0.7...1.4)
        p.saturation = .random(in: 0.5...1.5)
        p.hue = .random(in: -20...20)
        p.rotation = .random(in: -12...12)
        p.x = .random(in: -0.1...0.1); p.y = .random(in: -0.1...0.1)
        p.zoom = .random(in: 0.85...1.25)
        p.blur = .random(in: 0...3); p.noise = .random(in: 0...0.12)
        p.erase = .random(in: 0...0.25); p.perspective = .random(in: -0.1...0.1)
        p.flip = false; p.gray = false
    }
    private func transformed(_ image: NSImage) -> NSImage? {
        var rect = CGRect(origin: .zero, size: image.size)
        guard let cg = image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else { return nil }
        var input = CIImage(cgImage: cg)
        let scale = min(1, 640 / max(input.extent.width, input.extent.height))
        input = input.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let bounds = input.extent
        let color = CIFilter.colorControls()
        color.inputImage = input
        color.brightness = Float(p.brightness); color.contrast = Float(p.contrast)
        color.saturation = Float(p.gray ? 0 : p.saturation)
        input = color.outputImage ?? input
        let hue = CIFilter.hueAdjust()
        hue.inputImage = input; hue.angle = Float(p.hue * .pi / 180)
        input = hue.outputImage ?? input
        let transform = CGAffineTransform(translationX: bounds.midX + p.x*bounds.width, y: bounds.midY + p.y*bounds.height)
            .rotated(by: p.rotation * .pi / 180)
            .scaledBy(x: p.flip ? -p.zoom : p.zoom, y: p.zoom)
            .translatedBy(x: -bounds.midX, y: -bounds.midY)
        input = input.transformed(by: transform)
        if p.perspective != 0 {
            let filter = CIFilter.perspectiveTransform()
            filter.inputImage = input
            let e = input.extent, d = p.perspective * e.width
            filter.topLeft = CGPoint(x: e.minX+d, y: e.maxY)
            filter.topRight = CGPoint(x: e.maxX-d, y: e.maxY)
            filter.bottomLeft = CGPoint(x: e.minX, y: e.minY)
            filter.bottomRight = CGPoint(x: e.maxX, y: e.minY)
            input = filter.outputImage ?? input
        }
        input = input.composited(over: CIImage(color: CIColor(red: 0, green: 0, blue: 0)).cropped(to: bounds)).cropped(to: bounds)
        if p.blur > 0 {
            input = input.clampedToExtent().applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: p.blur]).cropped(to: bounds)
        }
        if p.noise > 0 {
            let noise = Self.noiseImage.cropped(to: bounds).applyingFilter("CIColorMatrix", parameters: [
                "inputAVector": CIVector(x: 0, y: 0, z: 0, w: p.noise)
            ])
            input = noise.composited(over: input)
        }
        if p.erase > 0 {
            let w = bounds.width*p.erase, h = bounds.height*p.erase
            let patch = CGRect(x: bounds.midX-w/2, y: bounds.midY-h/2, width: w, height: h)
            input = CIImage(color: CIColor(red: 0.5, green: 0.5, blue: 0.5)).cropped(to: patch).composited(over: input)
        }
        guard let result = Self.context.createCGImage(input, from: bounds) else { return nil }
        return NSImage(cgImage: result, size: image.size)
    }
    private static let noiseImage: CIImage = {
        var seed: UInt64 = 12345
        var pixels = [UInt8]()
        for _ in 0..<(640*640) {
            seed = seed &* 6364136223846793005 &+ 1
            let v = UInt8(truncatingIfNeeded: seed >> 32)
            pixels.append(contentsOf: [v,v,v,255])
        }
        return CIImage(bitmapData: Data(pixels), bytesPerRow: 640*4, size: CGSize(width: 640,height: 640), format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
    }()
}


private struct EducationSegmentationExperiment: View {
    private struct Result: Decodable {
        let width: Int, height: Int, labels: [Int], names: [String], colors: [[Int]]
        let ms: Double, checkpoint: String
    }
    @State private var result: Result?
    @State private var original: NSImage?
    @State private var mask: NSImage?
    @State private var opacity = 0.5
    @State private var pixel: CGPoint?
    @State private var status = "Choose a recorded frame to run the fine-tuned model."
    @State private var busy = false
    @State private var frames: [URL] = []
    @State private var index = 0
    @State private var isolated: Int? = nil
    @State private var python = ".venv/bin/python"
    @State private var checkpointRoot = ""
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Interactive semantic segmentation · YOLO26s fine-tuned").font(.title2.bold())
            HStack {
                Button("Choose frames…") { choose() }.disabled(busy)
                Button("Previous") { run(index-1) }.disabled(busy || index <= 0)
                Button("Next") { run(index+1) }.disabled(busy || index+1 >= frames.count)
                Button("Run inference") { run(index) }.disabled(busy || frames.isEmpty)
            }
            DisclosureGroup("Model and Python configuration") {
                TextField("Python executable", text: $python)
                HStack {
                    TextField("Fine-tuning directory", text: $checkpointRoot)
                    Button("Choose…") {
                        let panel = NSOpenPanel()
                        panel.canChooseDirectories = true; panel.canChooseFiles = false
                        if panel.runModal() == .OK { checkpointRoot = panel.url?.path ?? "" }
                    }
                }
            }.disabled(busy)
            Text(status).font(.caption).textSelection(.enabled)
            if busy { ProgressView() }
            if let result, let original, let mask {
                HStack(alignment: .top) {
                    panel("Original + overlay", original, overlay: mask, result: result)
                    panel("Class mask", mask, overlay: nil, result: result)
                }
                Slider(value: $opacity, in: 0...1) { Text("Overlay opacity") }
                Text("Overlay opacity: \(Int(opacity*100))% · \(result.width) × \(result.height) · \(result.ms.formatted(.number.precision(.fractionLength(1)))) ms (includes first prediction overhead)").font(.caption)
                if let pixel {
                    let x = min(result.width-1,max(0,Int(pixel.x*Double(result.width))))
                    let y = min(result.height-1,max(0,Int(pixel.y*Double(result.height))))
                    let k = result.labels[y*result.width+x]
                    if result.names.indices.contains(k) {
                        HStack {
                            Rectangle().fill(color(result,k)).frame(width: 20,height: 20)
                            Text("Mask pixel (\(x), \(y)): \(result.names[k]) · class ID \(k)").font(.headline)
                        }
                    }
                }
                Button("Show all classes") { isolated = nil }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 125))], alignment: .leading) {
                    ForEach(result.names.indices, id: \.self) { k in
                        Button {
                            isolated = isolated == k ? nil : k
                        } label: {
                            HStack {
                                Rectangle().fill(color(result,k)).frame(width: 12,height: 12)
                                Text(result.names[k]).font(.caption)
                                if isolated == k { Image(systemName: "checkmark") }
                            }
                        }.buttonStyle(.borderless)
                    }
                }
                Text("Checkpoint: \(result.checkpoint)").font(.caption2).foregroundStyle(.secondary)
                Text("Every pixel has a semantic class. Separate cars share the same class ID; instance segmentation would distinguish them. Click either image to inspect the corresponding native mask pixel.").font(.caption)
            }
        }.task { discover() }
    }
    private func color(_ r: Result,_ k: Int) -> Color {
        let c = r.colors[k]
        return Color(red: Double(c[0])/255,green: Double(c[1])/255,blue: Double(c[2])/255)
    }
    private func panel(_ title: String,_ image: NSImage,overlay: NSImage?,result r: Result) -> some View {
        VStack {
            Text(title).font(.headline)
            GeometryReader { geo in
                let ratio = (original?.size.width ?? 1) / max(1,original?.size.height ?? 1)
                let w = min(geo.size.width,geo.size.height*ratio)
                let h = w/ratio
                ZStack {
                    Image(nsImage: image).resizable().interpolation(overlay == nil ? .none : .high)
                    if let overlay {
                        Image(nsImage: isolatedMask(r) ?? overlay).resizable().interpolation(.none).opacity(opacity)
                    } else if isolated != nil, let filtered = isolatedMask(r) {
                        Color.black
                        Image(nsImage: filtered).resizable().interpolation(.none)
                    }
                    if let pixel {
                        Circle().strokeBorder(.white,lineWidth: 2).frame(width: 12,height: 12)
                            .position(x: pixel.x*w,y: pixel.y*h)
                    }
                }.frame(width: w,height: h).clipped().contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                        pixel = CGPoint(x: min(0.999999,max(0,v.location.x/max(1,w))),y: min(0.999999,max(0,v.location.y/max(1,h))))
                    })
                    .frame(maxWidth: .infinity,maxHeight: .infinity)
            }.frame(height: 240)
        }.frame(maxWidth: .infinity)
    }
    private func isolatedMask(_ r: Result) -> NSImage? {
        guard let k = isolated else { return nil }
        let c = r.colors[k]
        var bytes = [UInt8]()
        for label in r.labels {
            bytes.append(contentsOf: [UInt8(c[0]),UInt8(c[1]),UInt8(c[2]),label == k ? 255 : 0])
        }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let cg = CGImage(width: r.width,height: r.height,bitsPerComponent: 8,bitsPerPixel: 32,bytesPerRow: r.width*4,space: CGColorSpaceCreateDeviceRGB(),bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),provider: provider,decode: nil,shouldInterpolate: false,intent: .defaultIntent) else { return nil }
        return NSImage(cgImage: cg,size: NSSize(width: r.width,height: r.height))
    }
    private func discover() {
        let d = UserDefaults.standard
        let active = d.string(forKey: "GameAINet.folderProject.active") ?? ""
        let paths = d.stringArray(forKey: "GameAINet.folderProject.recents") ?? []
        let preferred = paths.first { URL(fileURLWithPath: $0).lastPathComponent.lowercased() == "slowedet" } ?? active
        if !active.isEmpty { checkpointRoot = URL(fileURLWithPath: active).appendingPathComponent("detector-fine-tuning").path }
        guard !preferred.isEmpty else { return }
        let folder = URL(fileURLWithPath: preferred).appendingPathComponent("recordings")
        if let files = FileManager.default.enumerator(at: folder,includingPropertiesForKeys: nil,options: [.skipsHiddenFiles]) {
            for case let url as URL in files where ["jpg","jpeg","png"].contains(url.pathExtension.lowercased()) {
                frames.append(url)
                if frames.count >= 100 { break }
            }
        }
        frames.sort { $0.path < $1.path }
        if !frames.isEmpty { status = "\(frames.count) recorded frames available. Run inference to begin." }
    }
    private func choose() {
        let panel = NSOpenPanel(); panel.allowedContentTypes = [.image]; panel.allowsMultipleSelection = true
        if panel.runModal() == .OK { frames = panel.urls; run(0) }
    }
    private func run(_ i: Int) {
        guard frames.indices.contains(i), !busy else { return }
        index = i; busy = true; result = nil; pixel = nil; isolated = nil
        status = "Running segmentation: \(frames[i].lastPathComponent)"
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let process = Process()
        process.executableURL = python.hasPrefix("/") ? URL(fileURLWithPath: python) : root.appendingPathComponent(python)
        process.currentDirectoryURL = root
        process.arguments = ["-u",root.appendingPathComponent("training/detector_benchmark.py").path,"--education-frame",frames[i].path,"--output",dir.path,"--fine-tuned-root",checkpointRoot]
        let pipe = Pipe(); process.standardOutput = pipe; process.standardError = pipe
        do {
            try process.run()
            DispatchQueue.global(qos: .userInitiated).async {
                let log = pipe.fileHandleForReading.readDataToEndOfFile()
                process.waitUntilExit()
                DispatchQueue.main.async {
                    defer { busy = false; try? FileManager.default.removeItem(at: dir) }
                    do {
                        guard process.terminationStatus == 0 else {
                            status = String(decoding: log.suffix(3000),as: UTF8.self); return
                        }
                        let r = try JSONDecoder().decode(Result.self,from: Data(contentsOf: dir.appendingPathComponent("result.json")))
                        guard r.width > 0, r.height > 0, r.labels.count == r.width*r.height,
                              r.colors.count == r.names.count, r.colors.allSatisfy({ $0.count == 3 && $0.allSatisfy { (0...255).contains($0) } }),
                              r.labels.allSatisfy({ r.names.indices.contains($0) }) else { status = "Invalid semantic mask"; return }
                        original = NSImage(contentsOf: dir.appendingPathComponent("original.png"))
                        mask = NSImage(contentsOf: dir.appendingPathComponent("mask.png"))
                        result = r; status = "Frame \(i+1)/\(frames.count) · \(frames[i].lastPathComponent)"
                    } catch { status = error.localizedDescription }
                }
            }
        } catch { busy = false; status = error.localizedDescription }
    }
}


#endif
private struct EducationImbalancePreview: View {
    @State private var majority = 99.0
    var body: some View {
        let n = Int(majority)*10
        VStack(alignment: .leading, spacing: 10) {
            Text("Accuracy trap: always predict class 1").font(.title2.bold())
            Text("Synthetic dataset · 1,000 examples")
            Slider(value: $majority,in: 1...99,step: 1) { Text("Class 1 percentage") }
            Text("Class 1: \(n) · Class 2: \(1000-n)")
            GeometryReader { g in
                HStack(spacing: 0) {
                    Rectangle().fill(Color.blue).frame(width: g.size.width*majority/100)
                    Rectangle().fill(Color.orange)
                }
            }.frame(height: 22)
            HStack {
                VStack(alignment: .leading) {
                    Text("Accuracy").font(.caption)
                    Text("\(Int(majority))%").font(.largeTitle.monospacedDigit())
                }
                Spacer()
                VStack(alignment: .leading) {
                    Text("Balanced accuracy").font(.caption)
                    Text("50%").font(.largeTitle.monospacedDigit())
                }
            }
            Grid(alignment: .center, horizontalSpacing: 18, verticalSpacing: 8) {
                GridRow { Text("Actual / predicted"); Text("Class 1"); Text("Class 2") }
                GridRow { Text("Class 1"); Text("\(n)").foregroundStyle(.green); Text("0") }
                GridRow { Text("Class 2"); Text("\(1000-n)").foregroundStyle(.red); Text("0") }
            }.monospacedDigit()
            Text("Recall: class 1 = 100%, class 2 = 0%. Balanced accuracy averages the two recalls regardless of their frequencies.")
            Text("The model never recognizes class 2, even when its ordinary accuracy approaches 100%.").font(.caption).foregroundStyle(.secondary)
        }
    }
}

private struct EducationFPSPreview: View {
    @State private var fps = 10.0
    @State private var speed = 1.0
    @State private var playing = true
    @State private var origin = Date()
    @State private var accumulated = 0.0
    private func elapsed(_ date: Date) -> Double {
        accumulated + (playing ? max(0,date.timeIntervalSince(origin))*speed : 0)
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Motion sampling demonstration").font(.title2.bold())
            Slider(value: $fps,in: 1...60,step: 1) { Text("Sample frame rate") }
            Text("Sample: \(Int(fps)) FPS · \(Int(1000/fps)) ms between frames")
            Slider(value: Binding(get: { speed },set: { newValue in
                let now = Date(); accumulated = elapsed(now); origin = now; speed = newValue
            }),in: 0.05...1,step: 0.05) { Text("Playback speed") }
            Text("Playback speed: \(Int(speed*100))%")
            HStack {
                Button(playing ? "Pause" : "Play") {
                    let now = Date(); accumulated = elapsed(now); origin = now; playing.toggle()
                }
                Button("Restart") { accumulated = 0; origin = Date() }
            }
            TimelineView(.animation(minimumInterval: 1.0/60,paused: !playing)) { timeline in
                let t = elapsed(timeline.date)
                VStack(alignment: .leading) {
                    track("Reference · 60 FPS",t,60,.blue)
                    track("Sample · \(Int(fps)) FPS",t,fps,.orange)
                }
            }
            Text("Both balls traverse the same distance in two simulated seconds. Their positions are sampled at different rates and held until the next sample. Slow playback changes observation speed, not the simulated FPS. Actual display refresh may limit the reference.").font(.caption).foregroundStyle(.secondary)
        }
    }
    private func track(_ label: String,_ time: Double,_ rate: Double,_ color: Color) -> some View {
        VStack(alignment: .leading) {
            Text(label).font(.caption.bold())
            GeometryReader { g in
                let sampled = floor(time*rate)/rate
                let phase = sampled.truncatingRemainder(dividingBy: 2)/2
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.12))
                    Path { p in
                        p.move(to: CGPoint(x: 12,y: g.size.height/2))
                        p.addLine(to: CGPoint(x: max(12,g.size.width-12),y: g.size.height/2))
                    }.stroke(Color.secondary.opacity(0.4),style: StrokeStyle(lineWidth: 1,dash: [4,4]))
                    Circle().fill(color).frame(width: 24,height: 24)
                        .position(x: 12+max(0,g.size.width-24)*phase,y: g.size.height/2)
                }
            }.frame(height: 48)
        }
    }
}

#if os(macOS)
private struct EducationResolutionPreview: View {
    @State private var source: NSImage?
    @State private var width = 64.0
    @State private var height = 64.0
    @State private var smooth = false
    @State private var zoom = 1.0
    @State private var status = "Choose a recorded frame."
    private static let context = CIContext()
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Interactive spatial resolution").font(.title2.bold())
            HStack {
                Button("Choose frame…") {
                    let panel = NSOpenPanel(); panel.allowedContentTypes = [.image]
                    if panel.runModal() == .OK, let url = panel.url { load(url) }
                }
                Button("Reset") { width = 64; height = 64; zoom = 1; smooth = false }
            }
            Text(status).font(.caption)
            HStack {
                VStack {
                    Text("Width: \(Int(width)) px")
                    Slider(value: $width,in: 8...512,step: 8) { Text("Width") }
                }
                VStack {
                    Text("Height: \(Int(height)) px")
                    Slider(value: $height,in: 8...512,step: 8) { Text("Height") }
                }
            }
            Toggle("Smooth (linear) display interpolation",isOn: $smooth)
            Slider(value: $zoom,in: 1...4,step: 0.25) { Text("Preview zoom") }
            Text("Zoom: \(zoom.formatted(.number.precision(.fractionLength(2))))× · \(Int(width*height)) pixels")
            if let source, let low = resized(source) {
                HStack {
                    preview("Original",source, true)
                    preview("\(Int(width)) × \(Int(height))",low,smooth)
                }
            }
            Text("Both previews show the same central region at the selected zoom. Independent width and height may distort the input aspect ratio; the low-resolution image is stretched back to the original aspect ratio for comparison. Upscaling cannot restore missing details.").font(.caption).foregroundStyle(.secondary)
        }.task { discover() }
    }
    private func preview(_ label: String,_ image: NSImage,_ interpolate: Bool) -> some View {
        VStack {
            Text(label).font(.headline)
            GeometryReader { g in
                let ratio = (source?.size.width ?? 1)/max(1,source?.size.height ?? 1)
                let w = min(g.size.width,g.size.height*ratio)
                let h = w/ratio
                Image(nsImage: image).resizable().interpolation(interpolate ? .low : .none)
                    .frame(width: w,height: h).scaleEffect(zoom)
                    .frame(width: w,height: h).clipped()
                    .frame(maxWidth: .infinity,maxHeight: .infinity)
            }.frame(height: 250)
        }.frame(maxWidth: .infinity)
    }
    private func resized(_ image: NSImage) -> NSImage? {
        var rect = CGRect(origin: .zero,size: image.size)
        guard let cg = image.cgImage(forProposedRect: &rect,context: nil,hints: nil),
              let ctx = CGContext(data: nil,width: Int(width),height: Int(height),bitsPerComponent: 8,bytesPerRow: Int(width)*4,space: CGColorSpaceCreateDeviceRGB(),bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cg,in: CGRect(x: 0,y: 0,width: width,height: height))
        guard let output = ctx.makeImage() else { return nil }
        return NSImage(cgImage: output,size: NSSize(width: width,height: height))
    }
    private func load(_ url: URL) {
        source = NSImage(contentsOf: url)
        status = source == nil ? "Unable to decode image." : url.lastPathComponent
    }
    private func discover() {
        let d = UserDefaults.standard
        let paths = d.stringArray(forKey: "GameAINet.folderProject.recents") ?? []
        let active = d.string(forKey: "GameAINet.folderProject.active") ?? ""
        let ordered = paths.filter { URL(fileURLWithPath: $0).lastPathComponent.lowercased() == "slowedet" } + [active]
        for path in ordered where !path.isEmpty {
            let folder = URL(fileURLWithPath: path).appendingPathComponent("recordings")
            if let files = FileManager.default.enumerator(at: folder,includingPropertiesForKeys: nil,options: [.skipsHiddenFiles]) {
                for case let url as URL in files where ["jpg","jpeg","png","heic"].contains(url.pathExtension.lowercased()) {
                    load(url)
                    if source != nil { return }
                }
            }
        }
    }
}

#endif
