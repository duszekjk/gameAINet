"""Windows GameAINet desktop: Recording, Training and Play."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from training_ui import TrainingApp
from play_ui import PlayApp
from recording_ui import RecordingApp

# TrainingApp is a Tk root; embed Play as a tab in its existing notebook.
class GameAINetApp(TrainingApp):
    def __init__(self):
        super().__init__()
        self.title("GameAINet — Windows")
        icon = Path(__file__).resolve().parent.parent / "GameAINet-icons" / "GameAINet.ico"
        if icon.is_file():
            try:
                self.iconbitmap(default=str(icon))
            except tk.TclError:
                pass
        recording = RecordingApp(self.notebook)
        self.notebook.insert(0, recording, text="Recording")
        self.recording = recording
        play = PlayApp(self.notebook)
        self.notebook.add(play, text="Play")
        self.play = play
        self.notebook.select(0)

    def _close(self):
        if self.recording.process is not None and self.recording.process.poll() is None:
            self.recording.stop()
            self.after(200, self._close)
            return
        if self.play.engine.thread and self.play.engine.thread.is_alive():
            self.play.engine.stop()
            self.after(200, self._close)
            return
        self.recording.close()
        self.play.close()
        super()._close()


if __name__ == "__main__":
    GameAINetApp().mainloop()
