# GameAINet — macOS interaction recorder

A native **SwiftUI macOS app** to record game screenshots and independently timestamped keyboard/mouse events for future imitation-learning experiments. This is the first milestone: **capture only**; no model training or inference yet.

## Build and launch

Requires **macOS 13+** and Xcode with the macOS SDK.

```bash
git clone https://github.com/duszekjk/gameAINet.git
cd gameAINet
swift run GameAINet
```

Alternatively open `Package.swift` in Xcode and run the `GameAINet` executable scheme. The repository's old Python scripts are historical experiments and are not part of this app.

In **System Settings → Privacy & Security**, grant the app **Screen & System Audio Recording** and **Input Monitoring**. Restart the executable if macOS asks. Some games block system-level input monitoring or capture; exclusive fullscreen games may behave differently from windowed/borderless mode.

## Recorder features

- Capture an entire display, its center crop, or one selected window.
- Output original, half, quarter, or custom resolution.
- 1–20 FPS and JPEG/PNG output.
- Every keyboard down/up and modifier transition, physical keycodes, mouse move/drag/down/up and scroll event, with timestamps independent from screenshots.
- Mouse absolute, capture-relative, and normalized coordinates.
- One session directory per recording; no network uploads.

Recording is started/stopped from the SwiftUI window (Cmd-R to start, Cmd-. to stop while the window has focus). Hotkeys are **not global**, so use the window controls to stop; a global emergency hotkey is future work.

## Session layout

```text
session_.../
  metadata.json
  frames.jsonl
  events.jsonl
  frames/
    000000.jpg
    000001.jpg
```

Time values `t` in both JSONL logs are seconds from the same monotonic session clock. Screenshot frame entries have a path and dimensions. Key events are discrete (including transient presses between screenshots). For later training, reconstruct key/button state by replaying the input-event stream and pairing it with the frame timeline.

## Known limitations and next validation

This initial code has **not yet been compiled or run on macOS hardware**. First validate permission prompts, output timestamps, frame dimensions, source/window selection, and input completeness on your Mac Studio. Window movement, switching displays during recording, secure text entry, key states already held at start, and dropped-frame reporting still require additional handling. Screenshot timing is recorded when the frame is processed rather than the sample's presentation timestamp; that should be refined during timing validation.

The older Python scripts use PlaidML and dated Keras interfaces. They are intentionally untouched and not needed for capture.
