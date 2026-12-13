"""Offline tests for the Windows capture format (no display necessary)."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from windows_record import Session, keycode, source_at, EVENT_COLUMNS, FRAME_COLUMNS


class RecordingTests(unittest.TestCase):
    def test_source_bounds(self):
        sources = [{}, {"left": -100, "top": 0, "width": 200, "height": 100}]
        self.assertEqual(source_at(sources, 1)["left"], -100)
        with self.assertRaises(ValueError):
            source_at(sources, 0)
        with self.assertRaises(ValueError):
            source_at(sources, 2)

    def test_session_files_and_held_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "session"
            source = {"left": -100, "top": 10, "width": 200, "height": 100}
            session = Session(root, source, 10, (64, 32), "png", 85, False, False)
            class Key:
                vk = 0x41
            self.assertEqual(keycode(Key()), 65)
            session.on_press(Key())
            session.on_press(Key())  # Repeat does not create another event
            session.save_frame(Image.new("RGB", (200, 100)), session.start + 0.1)
            session.on_release(Key())
            session.close()
            metadata = json.loads((root / "metadata.json").read_text())
            self.assertEqual(metadata["format_version"], 2)
            self.assertEqual(metadata["keycode_namespace"], "windows_virtual_key")
            with (root / "frames.csv").open(newline="") as f:
                frames = list(csv.DictReader(f))
            with (root / "events.csv").open(newline="") as f:
                events = list(csv.DictReader(f))
            self.assertEqual(set(frames[0]), set(FRAME_COLUMNS))
            self.assertEqual(set(events[0]), set(EVENT_COLUMNS))
            self.assertEqual(frames[0]["held_keys"], "65")
            self.assertEqual([x["type"] for x in events], ["key_down", "key_up"])
            self.assertEqual(Image.open(root / frames[0]["file"]).size, (64, 32))

    def test_both_modes(self):\n        with tempfile.TemporaryDirectory() as temp:\n            source = {"left": 0, "top": 0, "width": 100, "height": 100}\n            for mode in ("screenshots", "yolo", "both"):\n                session = Session(Path(temp) / mode, source, 5, None, "png", 80,\n                                  False, False, mode=mode)\n                index = session.save_frame(Image.new("RGB", (100, 100)), session.start + 0.1)\n                session.save_detections(index, [{"class_id": 2, "confidence": .9,\n                                               "xyxy": [1., 2., 30., 40.]}],\n                                        session.start + 0.1, 100, 100)\n                session.close()\n                self.assertEqual((session.base / "frames" / "000000.png").exists(), mode != "yolo")\n                self.assertEqual((session.base / "detections.jsonl").exists(), mode != "screenshots")\n                with (session.base / "frames.csv").open(newline="") as f:\n                    row = next(csv.DictReader(f))\n                self.assertEqual(bool(row["file"]), mode != "yolo")\n                if mode != "screenshots":\n                    detected = json.loads((session.base / "detections.jsonl").read_text())\n                    self.assertEqual(detected["index"], int(row["index"]))\n                    self.assertAlmostEqual(detected["t"], float(row["t"]))\n\n    def test_mouse_normalization(self):
        with tempfile.TemporaryDirectory() as temp:
            session = Session(Path(temp) / "s", {"left": -10, "top": 20, "width": 100, "height": 50},
                              10, None, "jpeg", 80, False, False)
            session.on_move(0, 30)
            session.on_move(10, 40)
            session.flush_mouse()
            session.close()
            with (session.base / "events.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]["normalized_dx"]), 0.1)
            self.assertAlmostEqual(float(rows[0]["normalized_dy"]), 0.2)
            self.assertAlmostEqual(float(rows[0]["normalized_x"]), 0.2)


if __name__ == "__main__":
    unittest.main()
