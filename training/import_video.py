#!/usr/bin/env python3
"""Import MP4 gameplay video as an unlabeled GameAINet session (requires ffmpeg)."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path


def import_video(video, output, fps=5.0, aspect=4.0/3.0):
    video=Path(video)
    output=Path(output)
    if fps<=0 or aspect<=0 or not video.is_file():
        raise ValueError("Video must exist; FPS and aspect ratio must be positive")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required: brew install ffmpeg")
    metadata=output/"metadata.json"
    fingerprint={"source_video":str(video.resolve()),"source_size":video.stat().st_size,
                 "source_mtime_ns":video.stat().st_mtime_ns,"fps":fps,"aspect":aspect}
    if metadata.is_file() and (output/"frames.csv").is_file():
        try:
            old=json.loads(metadata.read_text())
            if all(old.get(key)==value for key,value in fingerprint.items()):
                print(f"Using previously imported video: {video.name}",flush=True)
                return
        except (ValueError,OSError):
            pass
    output.mkdir(parents=True,exist_ok=True)
    folder=output/"frames"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.jpg"):
        old.unlink()
    # Crop the central gameplay rectangle before downsampling/extraction.
    # This removes pillarboxing from 16:9 recordings of 4:3 games.
    ratio=format(aspect,".12g")
    crop=f"crop=trunc(min(iw\\,ih*{ratio})/2)*2:trunc(min(ih\\,iw/{ratio})/2)*2"
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-y",
                    "-i",str(video),"-vf",crop+f",fps={fps}",
                    "-start_number","0","-q:v","4",str(folder/"%08d.jpg")],check=True)
    frames=sorted(folder.glob("*.jpg"))
    if len(frames)<5:
        raise ValueError("Video must produce at least five frames")
    with (output/"frames.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["t","file","index","held_keys","held_mouse_buttons"])
        writer.writeheader()
        for index,frame in enumerate(frames):
            writer.writerow({"t":index/fps,"file":"frames/"+frame.name,"index":index,
                             "held_keys":"","held_mouse_buttons":""})
    metadata.write_text(json.dumps({**fingerprint,"frames":len(frames),"mode":"video_only",
                                    "controls_available":False},indent=2))
    print(f"Imported {len(frames)} cropped frames from {video.name}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--fps",type=float,default=5.0)
    parser.add_argument("--aspect",type=str,default="4:3",help="Gameplay width:height (default 4:3)")
    args=parser.parse_args()
    try:
        width,height=(float(value) for value in args.aspect.split(":"))
        import_video(args.video,args.output,args.fps,width/height)
    except (ValueError,ZeroDivisionError) as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
