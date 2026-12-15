"""Windows desktop UI for the shared GameAINet PyTorch training pipeline.

Uses training/train.py unchanged; no fork of the model or optimizer.
"""
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "training" / "train.py"
SETTINGS = Path.home() / ".gameainet-windows-training.json"

FIELDS = [
    ("dataset", "Dataset folder", "path", ""),
    ("output", "Output / checkpoints", "path", ""),
    ("epochs", "Epochs (additional when resuming)", "int", "20"),
    ("batch", "Batch size", "int", "2"),
    ("lr", "Learning rate", "float", "0.0001"),
    ("sequence", "Gradient accumulation frames", "int", "8"),
    ("backbone", "Image backbone", "choice", "mobilenet"),
    ("mouse", "Mouse mode", "choice", "auto"),
    ("loss", "Loss", "choice", "mse"),
    ("action-loss-scale", "Keyboard loss multiplier", "float", "100"),
    ("mouse-loss-scale", "Mouse loss multiplier", "float", "500"),
    ("state-clip", "Recurrent state input clip", "float", "1"),
    ("current-frame-dropout", "Current frame dropout", "float", "0.005"),
    ("control-history-dropout", "Control history dropout", "float", "0.005"),
    ("brightness", "Brightness jitter", "float", "0.2"),
    ("contrast", "Contrast jitter", "float", "0.2"),
    ("saturation", "Saturation jitter", "float", "0.2"),
    ("sharpness", "Sharpness jitter", "float", "0.25"),
    ("hue", "Hue jitter", "float", "0.02"),
    ("training-cache-gib", "Training RAM cache (GiB)", "float", "16"),
    ("validation-cache-gib", "Validation RAM cache (GiB)", "float", "4"),
    ("prefetch-steps", "Prefetch steps", "int", "8"),
    ("prefetch-workers", "Prefetch workers", "int", "4"),
    ("profile-steps", "Profile steps", "int", "8"),
    ("video-streams", "Video-only streams", "int", "1"),
    ("tbptt-frames", "TBPTT frames", "int", "4"),
    ("video-fps", "Imported video FPS", "float", "5"),
    ("video-aspect-width", "Video crop aspect width", "float", "4"),
    ("video-aspect-height", "Video crop aspect height", "float", "3"),
    ("epochsignal-url", "EpochSignal server URL", "str", ""),
    ("epochsignal-project", "EpochSignal project", "str", "gameainet"),
    ("epochsignal-version", "EpochSignal version", "str", ""),
]
CHOICES = {
    "backbone": ["mobilenet", "mobilenet_large", "resnet18", "resnet34", "resnet50",
                 "resnet101", "efficientnet", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4"],
    "mouse": ["auto", "cursor", "raw"],
    "loss": ["mse", "mae", "composite"],
}
FLAGS = [
    ("resume", "Resume latest.pt"),
    ("pretrained", "ImageNet pretrained weights"),
    ("future-frames", "Predict four future RGB frames"),
    ("color-augmentation", "Color augmentation"),
    ("no-disk-image-cache", "Disable disk image cache"),
]


def build_command(values, flags, python=sys.executable):
    """Pure command builder shared by the GUI and offline tests."""
    dataset = Path(values["dataset"]).expanduser()
    output = Path(values["output"]).expanduser()
    if not dataset.is_dir():
        raise ValueError("Choose an existing dataset directory.")
    if not values["output"].strip():
        raise ValueError("Choose an output directory.")
    if flags["resume"] and not (output / "latest.pt").is_file():
        raise ValueError("Resume requires output/latest.pt.")
    batch = int(values["batch"])
    video = int(values["video-streams"])
    if batch < 1 or video < 0 or video >= batch:
        raise ValueError("Video-only streams must be between 0 and batch size minus one.")
    if int(values["epochs"]) < 1:
        raise ValueError("Epochs must be positive.")
    args = [str(python), "-u", str(SCRIPT)]
    for name, _, kind, _ in FIELDS:
        value = values[name].strip()
        if name in ("dataset", "output"):
            args.extend(["--" + name, str(Path(value).expanduser().resolve())])
        elif value:
            if kind == "int":
                int(value)
            elif kind == "float":
                number = float(value)
                if not __import__("math").isfinite(number):
                    raise ValueError(name + " must be finite.")
            elif kind == "choice" and value not in CHOICES[name]:
                raise ValueError("Invalid choice for " + name)
            args.extend(["--" + name, value])
    args.extend("--" + name for name, _ in FLAGS if flags[name])
    return args


class TrainingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("GameAINet — Windows Training")
        self.geometry("1060x820")
        self.minsize(820, 560)
        self.vars = {name: tk.StringVar(value=default) for name, _, _, default in FIELDS}
        self.flags = {name: tk.BooleanVar(value=(name == "pretrained")) for name, _ in FLAGS}
        self.events = queue.Queue()
        self.process = None
        self.reader = None
        self._stop_requested = False
        self.loss_points = []
        self.preview_photos = []
        self._restore()
        self._layout()
        self.after(100, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _layout(self):
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Start training", command=self.start).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Stop training", command=self.stop).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Open output", command=self.open_output).pack(side="left", padx=4)
        self.status = tk.StringVar(value="Ready")
        ttk.Label(toolbar, textvariable=self.status).pack(side="left", padx=16)
        notebook = ttk.Notebook(self)
        self.notebook = notebook
        notebook.pack(fill="both", expand=True)
        options = ttk.Frame(notebook)
        notebook.add(options, text="Configuration")
        monitor = ttk.Frame(notebook)
        notebook.add(monitor, text="Training monitor")
        canvas = tk.Canvas(options, highlightthickness=0)
        scrollbar = ttk.Scrollbar(options, orient="vertical", command=canvas.yview)
        body = ttk.Frame(canvas, padding=12)
        body.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        for index, (name, label, kind, _) in enumerate(FIELDS):
            row, col = divmod(index, 2)
            cell = ttk.Frame(body, padding=5)
            cell.grid(row=row, column=col, sticky="ew", padx=6)
            ttk.Label(cell, text=label).pack(anchor="w")
            line = ttk.Frame(cell)
            line.pack(fill="x")
            if name == "epochs":
                ttk.Combobox(line, textvariable=self.vars[name], values=[5, 10, 20, 50, 100, 150, 200, 250, 300, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
                             state="readonly").pack(side="left", fill="x", expand=True)
            elif kind == "choice":
                ttk.Combobox(line, textvariable=self.vars[name], values=CHOICES[name],
                             state="readonly").pack(side="left", fill="x", expand=True)
            else:
                ttk.Entry(line, textvariable=self.vars[name], width=34).pack(
                    side="left", fill="x", expand=True)
                if kind == "path":
                    ttk.Button(line, text="Browse", command=lambda n=name: self.browse(n)).pack(side="left")
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        flagrow = (len(FIELDS) + 1) // 2
        for index, (name, label) in enumerate(FLAGS):
            ttk.Checkbutton(body, text=label, variable=self.flags[name]).grid(
                row=flagrow + index // 2, column=index % 2, sticky="w", padx=12, pady=5)
        ttk.Label(body, text="EpochSignal token: set EPOCHSIGNAL_TOKEN in the environment. "
                  "Windows uses the same training/train.py as macOS.", wraplength=800).grid(
                      row=flagrow + 4, column=0, columnspan=2, sticky="w", pady=12)
        self.progress = ttk.Progressbar(monitor, mode="indeterminate")
        self.progress.pack(fill="x", padx=10, pady=10)
        self.phase_text = tk.StringVar(value="Waiting for training")
        ttk.Label(monitor, textvariable=self.phase_text).pack(anchor="w", padx=10)
        self.loss_chart = tk.Canvas(monitor, height=210, background="white")
        self.loss_chart.pack(fill="x", padx=10, pady=6)
        self.loss_chart.bind("<Configure>", lambda event: self._draw_loss())
        self.preview_title = tk.StringVar(value="Prediction previews (after first epoch)")
        ttk.Label(monitor, textvariable=self.preview_title).pack(anchor="w", padx=10)
        self.preview_frame = ttk.Frame(monitor)
        self.preview_frame.pack(fill="x", padx=10, pady=5)
        self.metrics = tk.Text(monitor, height=9, state="disabled", font=("Consolas", 10))
        self.metrics.pack(fill="x", padx=10)
        ttk.Label(monitor, text="Training output (including epoch statistics and profiler)").pack(anchor="w", padx=10)
        self.log = tk.Text(monitor, state="disabled", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True, padx=10, pady=8)
        self.notebook = notebook

    def _draw_loss(self):
        canvas = self.loss_chart
        canvas.delete("all")
        width = max(canvas.winfo_width(), 320)
        left, right, top, bottom = 65, width - 18, 18, 178
        canvas.create_line(left, top, left, bottom, right, bottom, fill="#666666")
        if not self.loss_points:
            canvas.create_text(width // 2, 100, text="Waiting for epoch metrics", fill="#666666")
            return
        maximum = max(max(train, val) for _, train, val in self.loss_points)
        maximum = max(maximum * 1.1, 0.000001)
        first = min(p[0] for p in self.loss_points)
        last = max(p[0] for p in self.loss_points)
        for tick in range(5):
            y = bottom - (bottom - top) * tick / 4
            canvas.create_line(left, y, right, y, fill="#eeeeee")
            canvas.create_text(left - 5, y, text=f"{maximum * tick / 4:.3g}", anchor="e")
        for field, color, label in ((1, "#1675b9", "Train"), (2, "#d46a25", "Validation")):
            coords = []
            for point in self.loss_points:
                x = left + (right - left) * (point[0] - first) / max(1, last - first)
                y = bottom - (bottom - top) * point[field] / maximum
                coords.extend((x, y))
            if len(coords) >= 4:
                canvas.create_line(*coords, fill=color, width=2)
            else:
                x, y = coords
                canvas.create_oval(x-3, y-3, x+3, y+3, fill=color, outline=color)
        canvas.create_text(left, bottom + 14, text=str(first), anchor="w")
        canvas.create_text(right, bottom + 14, text=str(last), anchor="e")
        canvas.create_text(right - 140, top, text="Train", fill="#1675b9")
        canvas.create_text(right - 55, top, text="Validation", fill="#d46a25")

    def _show_preview(self, event):
        try:
            files = [Path(event[key]) for key in ("input", "predicted", "difference")]
            if not all(path.is_file() for path in files):
                return
            images = []
            for path in files:
                with Image.open(path) as source:
                    img = source.convert("RGB")
                    img.thumbnail((210, 170))
                    images.append(ImageTk.PhotoImage(img))
            for child in self.preview_frame.winfo_children():
                child.destroy()
            self.preview_photos = images
            for title, photo in zip(("Input", "Prediction", "Difference"), images):
                panel = ttk.Frame(self.preview_frame)
                panel.pack(side="left", padx=5)
                ttk.Label(panel, text=title).pack()
                ttk.Label(panel, image=photo).pack()
            self.preview_title.set("Epoch {} — {} prediction, session {}".format(event["epoch"], event["split"], event["session"]))
        except (OSError, ValueError, KeyError) as exc:
            self._append(self.log, "Preview error: " + str(exc))

    def browse(self, name):
        selected = filedialog.askdirectory(initialdir=self.vars[name].get() or str(ROOT))
        if selected:
            self.vars[name].set(selected)

    def _restore(self):
        try:
            saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
            for name, var in self.vars.items():
                if name in saved.get("values", {}):
                    var.set(str(saved["values"][name]))
            for name, var in self.flags.items():
                if name in saved.get("flags", {}):
                    var.set(bool(saved["flags"][name]))
        except (OSError, ValueError, TypeError):
            pass

    def _save(self):
        SETTINGS.write_text(json.dumps({
            "values": {n: v.get() for n, v in self.vars.items()},
            "flags": {n: v.get() for n, v in self.flags.items()},
        }, indent=2), encoding="utf-8")

    def _append(self, widget, line):
        widget.configure(state="normal")
        widget.insert("end", line + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def start(self):
        if self.process is not None:
            return
        try:
            values = {n: v.get() for n, v in self.vars.items()}
            flags = {n: v.get() for n, v in self.flags.items()}
            cmd = build_command(values, flags)
            self._save()
            self.process = subprocess.Popen(
                cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (ValueError, OSError) as exc:
            messagebox.showerror("Cannot start training", str(exc))
            self.process = None
            return
        self._stop_requested = False
        self.loss_points.clear()
        self._draw_loss()
        self.status.set("Training")
        self.progress.start(15)
        self.notebook.select(1)
        self._append(self.log, "$ " + subprocess.list2cmdline(cmd))
        proc = self.process
        self.reader = threading.Thread(target=self._read_output, args=(proc,), daemon=True)
        self.reader.start()

    def _read_output(self, proc):
        try:
            for line in proc.stdout:
                self.events.put(("line", line.rstrip("\r\n")))
            self.events.put(("exit", proc.wait()))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "line":
                    self._append(self.log, value)
                    try:
                        obj = json.loads(value)
                        if isinstance(obj, dict):
                            kind_name = obj.get("kind")
                            if kind_name in ("epoch", "progress", "profile"):
                                self._append(self.metrics, json.dumps(obj, ensure_ascii=False)[:900])
                            if kind_name == "epoch":
                                self.loss_points.append((int(obj["epoch"]), float(obj["train_loss"]), float(obj["val_loss"])))
                                self._draw_loss()
                                self.phase_text.set("Epoch {} / {} completed".format(obj["epoch"], obj["epochs"]))
                            elif kind_name == "progress":
                                self.phase_text.set("Epoch {} — {}: {}%".format(obj.get("epoch"), obj.get("phase"), obj.get("percent")))
                            elif kind_name == "preview" and obj.get("split") == "val":
                                self._show_preview(obj)
                    except (ValueError, TypeError):
                        pass
                elif kind == "exit":
                    self.progress.stop()
                    self.status.set(f"Stopped (exit {value})" if self._stop_requested else
                                    ("Finished" if value == 0 else f"Failed (exit {value})"))
                    self.process = None
                elif kind == "error":
                    self._append(self.log, "Reader error: " + value)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self._stop_requested = True
            self.status.set("Stopping...")
            self.process.terminate()

    def open_output(self):
        folder = Path(self.vars["output"].get()).expanduser()
        if folder.is_dir():
            os.startfile(str(folder))
        else:
            messagebox.showinfo("Output", "Output directory does not exist yet.")

    def _close(self):
        if self.process is not None and self.process.poll() is None:
            messagebox.showwarning("Training active", "Stop training before closing this window.")
            return
        self._save()
        self.destroy()


if __name__ == "__main__":
    TrainingApp().mainloop()
