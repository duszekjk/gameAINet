"""Session-by-session speedometer selection for GameAINet recordings.

Run from repository root (also used by macOS and Windows frontends):
  python training/speed_setup.py --dataset /path/to/recordings
The sample is from the middle of the session, not the first frame.
A box selected in one session carries forward to the next until redrawn.
"""
from __future__ import annotations

import argparse
import csv
import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk, colorchooser
import numpy as np

from PIL import Image, ImageTk
from speed_ocr import REGION_FILE, load_region, read_speed, prepare_crop


def sessions(root):
    root = Path(root).expanduser()
    if (root / "frames.csv").is_file():
        return [root]
    if not root.is_dir():
        raise ValueError(f"Dataset not found: {root}")
    return sorted(p.parent for p in root.rglob("frames.csv"))


def sample(session):
    with (session / "frames.csv").open(newline="", encoding="utf-8-sig") as file:
        frames = [row for row in csv.DictReader(file) if row.get("file") and
                  (session / row["file"]).is_file()]
    if not frames:
        return None
    return session / frames[len(frames) // 2]["file"]


class SpeedSelector:
    def __init__(self, dataset):
        self.items = [(folder, sample(folder)) for folder in sessions(dataset)]
        self.items = [(folder, frame) for folder, frame in self.items if frame]
        if not self.items:
            raise ValueError("No recording sessions with saved screenshots.")
        self.root = tk.Tk()
        self.root.title("GameAINet — speedometer location")
        self.root.minsize(800, 600)
        self.root.geometry("1100x800")
        self.root.configure(background="#e9e9e9")
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        self.root.report_callback_exception = self.report_error
        self.index = 0
        self.box = None
        self.drag_origin = None
        self.unit = tk.StringVar(value="km/h")
        self.status = tk.StringVar(value="")
        self.color = "#ffffff"
        self.filter_enabled = tk.BooleanVar(value=True)
        self.tolerance = tk.IntVar(value=60)
        self.picking = False
        bar = ttk.Frame(self.root)
        bar.pack(side="bottom", fill="x", padx=12, pady=8)
        ttk.Label(bar, textvariable=self.status).pack(side="left")
        ttk.Label(bar, text="Unit").pack(side="left", padx=(15,4))
        ttk.Combobox(bar, textvariable=self.unit, state="readonly",
                     values=["km/h", "mph"], width=6).pack(side="left")
        ttk.Button(bar, text="No speedometer", command=self.skip).pack(side="right", padx=5)
        ttk.Button(bar, text="Continue →", command=self.advance).pack(side="right")
        preview = ttk.Frame(self.root)
        preview.pack(side="bottom", fill="x", padx=12, pady=8)
        controls = ttk.Frame(preview)
        controls.pack(side="left", padx=8)
        ttk.Checkbutton(controls, text="Filter text color", variable=self.filter_enabled,
                        command=self.update_preview).pack(anchor="w")
        self.color_button = tk.Button(controls, text="Choose color", command=self.choose_color)
        self.color_button.pack(fill="x")
        ttk.Button(controls, text="Pick from screenshot", command=self.pick_color).pack(fill="x")
        ttk.Label(controls, text="Color tolerance").pack(anchor="w")
        tk.Scale(controls, from_=0, to=255, orient="horizontal", variable=self.tolerance,
                 command=lambda _: self.update_preview()).pack(fill="x")
        self.previews = []
        for title in ("Original crop", "OCR input"):
            panel = ttk.Frame(preview)
            panel.pack(side="left", expand=True, fill="both", padx=8)
            ttk.Label(panel, text=title).pack()
            label = ttk.Label(panel)
            label.pack()
            self.previews.append(label)
        self.canvas = tk.Canvas(self.root)
        self.canvas.pack(side="top", fill="both", expand=True, padx=10, pady=10)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.root.after_idle(self.show)

    def report_error(self, kind, value, traceback):
        messagebox.showerror("Speedometer configuration error", f"{kind.__name__}: {value}", parent=self.root)

    def show(self):
        folder, frame = self.items[self.index]
        with Image.open(frame) as source:
            self.image = source.convert("RGB")
        stored = load_region(folder)
        if stored:
            self.box = stored["box"]
            self.unit.set(stored["unit"])
            self.filter_enabled.set(stored.get("color") is not None)
            self.color = stored.get("color") or "#ffffff"
            self.tolerance.set(stored.get("tolerance",60))
        self.status.set(f"Session {self.index+1}/{len(self.items)}: {folder.name}")
        self.root.update_idletasks()
        self.draw()

    def draw(self):
        if not hasattr(self, "image"):
            return
        max_w = max(1, self.canvas.winfo_width()-10)
        max_h = max(1, self.canvas.winfo_height()-10)
        ratio = min(max_w/self.image.width, max_h/self.image.height, 1)
        w, h = max(1,int(self.image.width*ratio)), max(1,int(self.image.height*ratio))
        self.view_size = (w,h)
        self.photo = ImageTk.PhotoImage(self.image.resize((w,h)))
        self.canvas.delete("all")
        self.canvas.create_image(0,0,image=self.photo,anchor="nw")
        if self.box:
            x,y,bw,bh = self.box
            self.canvas.create_rectangle(x*w,y*h,(x+bw)*w,(y+bh)*h,
                                         outline="#00ff80",width=3)
        self.update_preview()

    def coordinates(self,event):
        w,h = self.view_size
        return (max(0,min(1,event.x/max(1,w))),
                max(0,min(1,event.y/max(1,h))))

    def region(self):
        return {"box": self.box, "unit": self.unit.get(),
                "color": self.color if self.filter_enabled.get() else None,
                "tolerance": self.tolerance.get(), "version": 2}

    def choose_color(self):
        _, color = colorchooser.askcolor(color=self.color, parent=self.root)
        if color:
            self.color = color
            self.filter_enabled.set(True)
            self.update_preview()

    def pick_color(self):
        self.picking = True
        self.canvas.configure(cursor="crosshair")

    def update_preview(self):
        if not hasattr(self, "previews"):
            return
        self.color_button.configure(background=self.color, foreground="#000000" if sum(int(self.color[i:i+2],16) for i in (1,3,5)) > 380 else "#ffffff")
        if not hasattr(self, "image") or not self.box or min(self.box[2:]) <= 0:
            for label in self.previews:
                label.configure(image="")
            return
        original, prepared = prepare_crop(np.asarray(self.image), self.region())
        if original is None:
            return
        for label, pixels in zip(self.previews, (original, prepared)):
            image = Image.fromarray(pixels)
            ratio = min(220/image.width, 95/image.height)
            image = image.resize((max(1,round(image.width*ratio)),max(1,round(image.height*ratio))))
            label.photo = ImageTk.PhotoImage(image)
            label.configure(image=label.photo)

    def press(self,event):
        if self.picking:
            x,y = self.coordinates(event)
            rgb = self.image.getpixel((min(self.image.width-1,int(x*self.image.width)),
                                       min(self.image.height-1,int(y*self.image.height))))
            self.color = "#%02x%02x%02x" % rgb
            self.filter_enabled.set(True)
            self.picking = False
            self.canvas.configure(cursor="")
            self.drag_origin = None
            self.update_preview()
            return
        self.drag_origin = self.coordinates(event)

    def drag(self,event):
        if not self.drag_origin:
            return
        x,y = self.drag_origin
        x2,y2 = self.coordinates(event)
        self.box = [min(x,x2),min(y,y2),abs(x2-x),abs(y2-y)]
        self.draw()

    def release(self,event):
        self.drag(event)
        self.drag_origin = None

    def save(self):
        if not self.box or self.box[2] < .003 or self.box[3] < .003:
            messagebox.showerror("Speedometer", "Draw a rectangle tightly around the speed digits.")
            return False
        folder, _ = self.items[self.index]
        from numpy import asarray
        try:
            value = read_speed(asarray(self.image), self.region())
        except Exception as exc:
            messagebox.showerror("OCR unavailable",str(exc))
            return False
        if value is None:
            if not messagebox.askyesno("No digits detected",
                        "OCR could not read this sample. Save the region anyway?"):
                return False
        else:
            if not messagebox.askyesno("Confirm speed",
                        f"Detected {value:.0f} km/h. Is the reading plausible?"):
                return False
        payload = self.region()
        (folder/REGION_FILE).write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
        return True

    def skip(self):
        folder,_ = self.items[self.index]
        (folder/REGION_FILE).unlink(missing_ok=True)
        self.box = None
        self.next()

    def advance(self):
        if self.save():
            self.next()

    def next(self):
        self.index += 1
        if self.index >= len(self.items):
            self.root.destroy()
        else:
            self.show()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",required=True)
    args = parser.parse_args()
    try:
        SpeedSelector(args.dataset).run()
    except Exception as exc:
        root = tk._default_root or tk.Tk()
        root.withdraw()
        messagebox.showerror("Speedometer configuration error", f"{type(exc).__name__}: {exc}", parent=root)
        root.destroy()
