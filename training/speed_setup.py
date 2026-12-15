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
from tkinter import messagebox, ttk

from PIL import Image, ImageTk
from speed_ocr import REGION_FILE, load_region, read_speed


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
        self.root.minsize(720, 520)
        self.index = 0
        self.box = None
        self.drag_origin = None
        self.unit = tk.StringVar(value="km/h")
        self.status = tk.StringVar(value="")
        self.preview = tk.Label(self.root)
        self.preview.pack(fill="both", expand=True, padx=10, pady=10)
        bar = ttk.Frame(self.root)
        bar.pack(fill="x", padx=12, pady=8)
        ttk.Label(bar, textvariable=self.status).pack(side="left")
        ttk.Label(bar, text="Unit").pack(side="left", padx=(15,4))
        ttk.Combobox(bar, textvariable=self.unit, state="readonly",
                     values=["km/h", "mph"], width=6).pack(side="left")
        ttk.Button(bar, text="No speedometer", command=self.skip).pack(side="right", padx=5)
        ttk.Button(bar, text="Continue →", command=self.advance).pack(side="right")
        self.canvas = tk.Canvas(self.preview)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.show()

    def show(self):
        folder, frame = self.items[self.index]
        self.image = Image.open(frame).convert("RGB")
        stored = load_region(folder)
        if stored:
            self.box = stored["box"]
            self.unit.set(stored["unit"])
        self.status.set(f"Session {self.index+1}/{len(self.items)}: {folder.name}")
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

    def coordinates(self,event):
        w,h = self.view_size
        return (max(0,min(1,event.x/max(1,w))),
                max(0,min(1,event.y/max(1,h))))

    def press(self,event):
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
            value = read_speed(asarray(self.image), {"box":self.box,"unit":self.unit.get()})
        except (RuntimeError, OSError) as exc:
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
        payload = {"box":self.box,"unit":self.unit.get(),"version":1}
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
    SpeedSelector(args.dataset).run()
