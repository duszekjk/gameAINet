"""Optional WASAPI default-output loopback, never microphone capture."""
import json
import threading
import time
import wave

class LoopbackRecorder:
    def __init__(self, folder, session_start):
        self.folder = folder
        self.session_start = session_start
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        if not self.ready.wait(5):
            self.stop.set()
            raise RuntimeError("Audio capture initialization timed out")
        if self.error:
            raise RuntimeError("Audio capture failed: " + self.error)

    def close(self):
        self.stop.set()
        self.thread.join(5)
        if self.thread.is_alive():
            raise RuntimeError("Audio capture did not stop cleanly")
        if self.error:
            raise RuntimeError("Audio capture failed: " + self.error)

    def _run(self):
        stream = None
        pa = None
        frames = 0
        metadata = {}
        try:
            import pyaudiowpatch as pyaudio
            pa = pyaudio.PyAudio()
            device = pa.get_default_wasapi_loopback()
            rate = int(device["defaultSampleRate"])
            channels = int(device["maxInputChannels"])
            if channels < 1:
                raise RuntimeError("No loopback input channels")
            stream = pa.open(format=pyaudio.paInt16, channels=channels,
                             rate=rate, input=True, input_device_index=device["index"],
                             frames_per_buffer=1024, start=False)
            with wave.open(str(self.folder / "audio.wav"), "wb") as out:
                out.setnchannels(channels)
                out.setsampwidth(2)
                out.setframerate(rate)
                stream.start_stream()
                metadata = {"source": "wasapi_default_output", "device": device["name"],
                            "sample_rate": rate, "channels": channels,
                            "start_offset_seconds": time.monotonic() - self.session_start,
                            "timestamp_note": "Approximate stream start relative to session monotonic clock"}
                self.ready.set()
                print("Audio capture started: " + device["name"], flush=True)
                while not self.stop.is_set():
                    available = stream.get_read_available()
                    if available <= 0:
                        self.stop.wait(.01)
                        continue
                    count = min(available, 4096)
                    data = stream.read(count, exception_on_overflow=True)
                    out.writeframesraw(data)
                    frames += len(data) // (2 * channels)
        except Exception as exc:
            self.error = str(exc)
            print("Audio capture error: " + self.error, flush=True)
        finally:
            self.ready.set()
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            if pa is not None:
                pa.terminate()
            if metadata:
                metadata.update({"frames": frames, "duration_seconds": frames / metadata["sample_rate"],
                                 "error": self.error})
                (self.folder / "audio.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
