"""Windows GameAINet desktop: Recording, Training and Play."""
import tkinter as tk
from tkinter import ttk
from training_ui import TrainingApp
from play_ui import PlayApp

# TrainingApp is a Tk root; embed Play as a tab in its existing notebook.
class GameAINetApp(TrainingApp):
    def __init__(self):
        super().__init__()
        self.title("GameAINet — Windows")
        play = PlayApp(self.notebook)
        self.notebook.add(play, text="Play")
        self.play = play

    def _close(self):
        if self.play.engine.thread and self.play.engine.thread.is_alive():
            self.play.engine.stop()
            self.after(200, self._close)
            return
        super()._close()


if __name__ == "__main__":
    GameAINetApp().mainloop()
