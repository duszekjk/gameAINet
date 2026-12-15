"""Windows recording tab using the shared session format and Windows recorder."""
import queue
import signal
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from play_ui import windows_list
from pynput import keyboard

ROOT = Path(__file__).resolve().parents[1]
RECORDER = ROOT / "education" / "racing-ai" / "windows_record.py"


class RecordingApp(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, padding=16)
        self.process = None
        self.events = queue.Queue()
        self.hotkey_down = False
        self.hotkey_listener = None
        self.output = tk.StringVar(value=str(ROOT / "recordings"))
        self.source = tk.StringVar(value="1")
        self.capture_area = tk.StringVar(value="Game window")
        self.game_window = tk.StringVar()
        self.game_windows = []
        self.fps = tk.StringVar(value="10")
        self.width = tk.StringVar(value="960")
        self.height = tk.StringVar(value="540")
        self.mode = tk.StringVar(value="screenshots")
        self.format = tk.StringVar(value="jpeg")
        self.quality = tk.StringVar(value="85")
        self.yolo = tk.StringVar(value="yolo11n.pt")
        self.confidence = tk.StringVar(value="0.25")
        self.keyboard = tk.BooleanVar(value=True)
        self.mouse = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Ready to record")
        self._layout()
        self.after(100, self._poll)
        self.refresh_windows()
        self.hotkey_listener = keyboard.Listener(on_press=self._hotkey_press,
                                                on_release=self._hotkey_release)
        self.hotkey_listener.start()

    def _hotkey_press(self, key):
        if key == keyboard.Key.f8 and not self.hotkey_down:
            self.hotkey_down = True
            self.events.put(("toggle", None))

    def _hotkey_release(self, key):
        if key == keyboard.Key.f8:
            self.hotkey_down = False

    def close(self):
        if self.hotkey_listener is not None:
            self.hotkey_listener.stop()
            self.hotkey_listener = None

    def _layout(self):
        ttk.Button(self, text="Configure speedometers…", command=self.configure_speed).pack(anchor="w", pady=6)
        ttk.Button(self, text="Equalize dataset…", command=lambda: self.configure_speed("equalize_dataset.py")).pack(anchor="w", pady=6)
        ttk.Label(self, text="Record a game session · F8 toggles recording", font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(0,12))
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x",pady=8)
        ttk.Button(toolbar,text="Start recording",command=self.start).pack(side="left",padx=4)
        ttk.Button(toolbar,text="Stop recording",command=self.stop).pack(side="left",padx=4)
        ttk.Label(toolbar,textvariable=self.status).pack(side="left",padx=12)
        panel = ttk.Frame(self)
        panel.pack(fill="x")
        def field(label, var, row, options=None):
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=6)
            if options:
                widget = ttk.Combobox(panel, textvariable=var, values=options, state="readonly")
            else:
                widget = ttk.Entry(panel, textvariable=var)
            widget.grid(row=row, column=1, sticky="ew", padx=8, pady=6)
        field("Output directory", self.output, 0)
        ttk.Button(panel, text="Browse", command=self.browse).grid(row=0,column=2)
        field("Display number (1-based)", self.source, 1)
        ttk.Label(panel,text="Capture area").grid(row=10,column=0,sticky="w",padx=8,pady=6)
        ttk.Combobox(panel,textvariable=self.capture_area,values=("Game window","Display"),state="readonly").grid(row=10,column=1,sticky="ew",padx=8,pady=6)
        ttk.Label(panel,text="Game window").grid(row=11,column=0,sticky="w",padx=8,pady=6)
        self.window_combo = ttk.Combobox(panel,textvariable=self.game_window,state="readonly")
        self.window_combo.grid(row=11,column=1,sticky="ew",padx=8,pady=6)
        ttk.Button(panel,text="Refresh windows",command=self.refresh_windows).grid(row=11,column=2,padx=4)
        field("Frames per second", self.fps, 2)
        field("Width", self.width, 3)
        field("Height", self.height, 4)
        field("Recording mode", self.mode, 5, ("screenshots","yolo","both"))
        field("Image format", self.format, 6, ("jpeg","png"))
        field("JPEG quality", self.quality, 7)
        field("YOLO weights", self.yolo, 8)
        field("YOLO confidence", self.confidence, 9)
        panel.columnconfigure(1,weight=1)
        checks = ttk.Frame(self)
        checks.pack(fill="x",pady=8)
        ttk.Checkbutton(checks,text="Record keyboard",variable=self.keyboard).pack(side="left",padx=8)
        ttk.Checkbutton(checks,text="Record mouse",variable=self.mouse).pack(side="left",padx=8)
        buttons = ttk.Frame(self)
        buttons.pack(fill="x",pady=8)
        ttk.Button(buttons,text="List displays",command=self.list_sources).pack(side="left",padx=4)
        ttk.Label(self,textvariable=self.status,wraplength=800).pack(anchor="w",pady=6)
        self.log = tk.Text(self,height=10,state="disabled")
        self.log.pack(fill="both",expand=True)

    def refresh_windows(self):
        try:
            self.game_windows = windows_list()
            self.window_combo["values"] = [f"{title} [HWND {hwnd}]" for hwnd,title in self.game_windows]
        except Exception as exc:
            self.status.set("Window discovery failed: "+str(exc))

    def browse(self):
        path = filedialog.askdirectory()
        if path:
            self.output.set(path)

    def _append(self, text):
        self.log.configure(state="normal")
        self.log.insert("end",text+"\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _launch(self, args):
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("A recording process is already active.")
        self.process = subprocess.Popen([sys.executable,"-u",str(RECORDER),*args],
            cwd=str(ROOT),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,bufsize=1,creationflags=getattr(subprocess,"CREATE_NEW_PROCESS_GROUP",0))
        process = self.process
        def reader():
            try:
                for line in process.stdout:
                    self.events.put(("log",line.rstrip()))
                self.events.put(("exit",process.wait()))
            except Exception as exc:
                self.events.put(("error",str(exc)))
        threading.Thread(target=reader,daemon=True).start()

    def list_sources(self):
        try:
            self._launch(["--list-sources"])
        except Exception as exc:
            messagebox.showerror("Displays",str(exc))

    def configure_speed(self, script="speed_setup.py"):
        subprocess.Popen([sys.executable, str(ROOT / "training" / script),
                          "--dataset", self.output.get()], cwd=str(ROOT))

    def start(self):
        try:
            fps = float(self.fps.get())
            width, height = int(self.width.get()),int(self.height.get())
            source = int(self.source.get())
            quality = int(self.quality.get())
            confidence = float(self.confidence.get())
            if not (0 < fps <= 120 and width >= 16 and height >= 16 and source >= 1 and 1 <= quality <= 100 and 0 < confidence <= 1):
                raise ValueError("Invalid recording parameters.")
            args = ["--source",str(source),"--output",self.output.get(),
                    "--fps",str(fps),"--size",str(width),str(height),
                    "--mode",self.mode.get(),"--format",self.format.get(),
                    "--quality",str(quality),"--yolo",self.yolo.get(),
                    "--confidence",str(confidence)]
            if self.capture_area.get() == "Game window":
                index = self.window_combo.current()
                if index < 0:
                    raise ValueError("Select a game window, then press Start recording.")
                args.extend(["--window",str(self.game_windows[index][0])])
            if not self.keyboard.get():
                args.append("--no-keyboard")
            if not self.mouse.get():
                args.append("--no-mouse")
            self._launch(args)
            self.status.set("Recording — use Stop to finish.")
        except Exception as exc:
            self.status.set("Cannot start: "+str(exc))
            self._append("ERROR: "+repr(exc))
            messagebox.showerror("Recording",str(exc))

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.status.set("Stopping recording...")
            try:
                self.process.send_signal(signal.CTRL_BREAK_EVENT)
            except Exception as exc:
                self.status.set("Stop failed: "+str(exc))
                self._append("STOP ERROR: "+repr(exc))

    def _poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "toggle":
                    if self.process is not None and self.process.poll() is None:
                        self.stop()
                    else:
                        self.start()
                elif kind == "log":
                    self._append(value)
                elif kind == "exit":
                    self.status.set("Recording stopped (exit code "+str(value)+")")
                    self.process = None
                else:
                    self.status.set("Recording error: "+value)
        except queue.Empty:
            pass
        self.after(100,self._poll)
