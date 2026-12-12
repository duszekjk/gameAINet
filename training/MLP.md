# Optional macOS YOLO boxes → MLP mode

The **Training** tab now has two approaches:

- **Vision + controls (advanced)** remains the default. The existing PyTorch image/recurrent trainer, settings and top-level best.pt/latest.pt are unchanged.
- **YOLO boxes → MLP** is independent. A frozen pretrained detector processes existing GameAINet recordings once; a small dense neural network is trained only on cached numerical features, never the images.

## Setup

From the repository root on macOS:

~~~bash
bash training/setup.sh
.venv/bin/python -m pip install -r training/mlp-requirements.txt
swift run GameAINet
~~~

Select a directory containing original Recorder sessions (frames.csv, events.csv, frames/*.jpg), or a single session. Recording is unchanged. Choose the YOLO detector, keycodes and dense-network settings. Click **Preprocess dataset**, then **Train MLP**. Train automatically reuses the cache or regenerates it when model selection, confidence, keycodes or source images change.

## Pretrained detectors

- **YOLOPv2** (official TorchScript checkpoint): traffic-object detections plus drivable-area/lane masks. Its dedicated adapter samples the drivable road’s left/right edges at five fixed image heights (plus a validity flag per height), while lane-marking regions remain approximate bounding boxes. Experimental on macOS; may fall back to CPU if MPS lacks an operator.
- **BDD100K YOLO11n/YOLO11s**: pretrained driving-scene object detection (dronefreak models on Hugging Face), including signs/lights.
- **CARLA YOLO11s driving scene**: pretrained simulated-driving objects (UNIC0RN-Zhu on Hugging Face).
- **YOLO11n/s, YOLOv8n/s, YOLO26n**: general-purpose COCO object detection.
- **Custom**: existing pretrained Ultralytics-compatible .pt object detector. YOLOPv2's raw checkpoint is not compatible with this generic setting; choose the specific YOLOPv2 entry instead.

No detector is trained or fine-tuned. Downloads occur on first selection and require internet access. Check the original model and Ultralytics licenses before redistribution or deployment.

## Input and output contract

A row has **15 slots** with deterministic confidence-first ordering. Every slot contains a one-hot vector of **only the classes observed in the preprocessed dataset**, normalized center_x, center_y, width, height, confidence and a binary **present** flag. The class mapping is saved in the checkpoint; unseen classes at playback are ignored. Missing slots are zero-filled. Therefore the input dimension is 15 × (observed_class_count + 6), plus 15 road-shape values for YOLOPv2. Each of five road cross-sections has normalized left and right boundaries and a validity flag. A different detector or dataset may change the observed class count.

The MLP outputs four independent probabilities corresponding to **accelerate, brake, left, right**. Targets are taken from the recorder's held_keys at each screenshot timestamp, not from guessed future events. Default macOS keycodes are 126,125,123,124 (arrow keys); edit the field for WASD or other controls. Simultaneous keys are supported.

Preprocessing exports output/mlp/preprocessed/HASH.npz plus metadata JSON. Training outputs only output/mlp/best.pt, output/mlp/latest.pt and output/mlp/metrics.csv; advanced checkpoints remain untouched. Loss: BCE with positive-class weighting; validation: final 10% of frames **within each recording**. Video-only imports without events.csv are skipped.

The **Play** tab automatically points to the MLP checkpoint when that training approach is selected, using the existing ScreenCaptureKit game-window capture and key-injection controls. The detector must also run during gameplay; inference speed is therefore dominated by YOLO, not by the small MLP. The same saved detector class vocabulary and slot encoding are reused.

The first version uses the existing 5 FPS live capture interval. **Not yet benchmarked end-to-end on macOS**: verify each game, OS permissions, YOLOPv2 TorchScript compatibility, inference latency and steering before relying on live control.

## CLI and tests

~~~bash
.venv/bin/python training/mlp_pipeline.py prepare --dataset /path/to/sessions --output /path/to/checkpoints --detector bdd11n
.venv/bin/python training/mlp_pipeline.py train --dataset /path/to/sessions --output /path/to/checkpoints --detector bdd11n --hidden 256,128 --epochs 20
.venv/bin/python -m unittest training.tests.test_mlp_pipeline
~~~

The existing windows-labs/education/racing-ai prototype remains on its own branch and uses a different 10-slot / planned-key-event protocol. This macOS pipeline implements the revised 15-slot / held-key protocol and does not change Windows code.

## Limitations

Object detections alone cannot fully describe track geometry. YOLOPv2 road boundaries are five coarse horizontal samples; complicated topology or gaps may be lost. Lane-marking regions still use approximate bounding boxes. Box ordering may change between adjacent frames. The MLP currently has no temporal memory or mouse control. An end-to-end test on actual gameplay footage is needed to assess the suitability of all pretrained models.
