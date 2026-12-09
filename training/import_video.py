#!/usr/bin/env python3
"""Import gameplay video as an unlabeled GameAINet session (requires ffmpeg)."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=5.0)
    args = parser.parse_args()
    if args.fps <= 0 or not args.video.is_file():
        parser.error("Provide an existing video and positive FPS")
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required (brew install ffmpeg)")
    args.output.mkdir(parents=True, exist_ok=True)
    folder = args.output / "frames"
    folder.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-i", str(args.video), "-vf", f"fps={args.fps}", "-start_number", "0",
                    str(folder / "%08d.jpg")], check=True)
    frames = sorted(folder.glob("*.jpg"))
    if len(frames) < 5:
        raise ValueError("Video must produce at least five frames")
    with (args.output / "frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["t", "file", "index", "held_keys", "held_mouse_buttons"])
        writer.writeheader()
        for index, frame in enumerate(frames):
            writer.writerow({"t": index / args.fps, "file": "frames/" + frame.name,
                             "index": index, "held_keys": "", "held_mouse_buttons": ""})
    (args.output / "metadata.json").write_text(json.dumps({
        "source_video": str(args.video), "fps": args.fps, "frames": len(frames),
        "mode": "video_only", "controls_available": False
    }, indent=2))
    print(f"Imported {len(frames)} video-only frames to {args.output}")

if __name__ == "__main__":
    main()
