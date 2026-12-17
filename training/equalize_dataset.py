"""Split recording folders into balanced sessions, retaining originals outside dataset."""
import argparse
import csv
import json
import math
import shutil
import statistics
import tempfile
from pathlib import Path
from tkinter import Tk, messagebox


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


MINIMUM_SEGMENT_SECONDS = 25.0


def segment_duration(rows):
    # Use actual recorded timestamps, not frame counts or nominal FPS.
    try:
        start, end = float(rows[0]["t"]), float(rows[-1]["t"])
        return end - start if math.isfinite(start) and math.isfinite(end) else 0
    except (KeyError, ValueError, TypeError, IndexError):
        return 0


def plan(root, minimum_seconds=MINIMUM_SEGMENT_SECONDS):
    groups = {}
    for p in sorted(root.rglob("frames.csv")):
        fields, rows = read_rows(p)
        if rows:
            groups.setdefault(p.parent.parent, []).append((p.parent, fields, rows))
    result = []
    for sessions in groups.values():
        median = statistics.median(len(rows) for _, _, rows in sessions)
        for folder, fields, rows in sessions:
            count = min(len(rows), math.floor(len(rows)/median + .5))
            count = min(count, max(1, int(segment_duration(rows) / minimum_seconds)))
            while count > 1:
                if all(segment_duration(rows[i*len(rows)//count:(i+1)*len(rows)//count])
                       >= minimum_seconds for i in range(count)):
                    break
                count -= 1
            if count > 1:
                result.append((folder, fields, rows, count))
    return result


def split(folder, fields, rows, count, backup, minimum_seconds=MINIMUM_SEGMENT_SECONDS):
    if any(segment_duration(rows[i*len(rows)//count:(i+1)*len(rows)//count])
           < minimum_seconds for i in range(count)):
        raise ValueError("Equalization would create a session shorter than the minimum duration.")
    # Preserve absolute session-relative timestamps and event history:
    # input state at a split boundary may depend on earlier events.
    targets = [folder.with_name(folder.name + f"_part{i+1:03d}") for i in range(count)]
    if any(p.exists() for p in targets):
        raise FileExistsError(f"Split target already exists: {folder}")
    stage = Path(tempfile.mkdtemp(prefix=".equalize-", dir=backup))
    published = []
    try:
        for i, target in enumerate(targets):
            out = stage / target.name
            out.mkdir()
            chunk = rows[i*len(rows)//count:(i+1)*len(rows)//count]
            for row in chunk:
                rel = Path(row["file"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe frame path: {rel}")
                dest = out / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copy2(folder / rel, dest)
            write_rows(out / "frames.csv", fields, chunk)
            for name in ("events.csv", "speed_region.json", "metadata.json", "game_audio.m4a"):
                if (folder/name).is_file():
                    shutil.copy2(folder/name, out/name)
            if (folder/"speed.csv").is_file():
                sf, sr = read_rows(folder/"speed.csv")
                names = {r["file"] for r in chunk}
                write_rows(out/"speed.csv", sf, [r for r in sr if r.get("file") in names])
            (out/"equalized_from.json").write_text(json.dumps({
                "source": folder.name, "part": i+1, "parts": count,
                "first_frame": i*len(rows)//count,
                "end_frame_exclusive": (i+1)*len(rows)//count
            }, indent=2))
        original = backup / folder.name
        if original.exists():
            raise FileExistsError(original)
        folder.rename(original)
        try:
            for target in targets:
                (stage/target.name).rename(target)
                published.append(target)
        except Exception:
            for target in published:
                shutil.rmtree(target)
            original.rename(folder)
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--yes", action="store_true", help="Run without tkinter confirmation (native UI confirms)")
    parser.add_argument("--minimum-seconds", type=float, default=MINIMUM_SEGMENT_SECONDS)
    args = parser.parse_args()
    if not math.isfinite(args.minimum_seconds) or args.minimum_seconds < MINIMUM_SEGMENT_SECONDS:
        parser.error("--minimum-seconds must be at least 25")
    root = Path(args.dataset).expanduser().resolve()
    ui = None if args.yes else Tk()
    if ui is not None: ui.withdraw()
    try:
        if not root.is_dir():
            raise ValueError(f"Dataset not found: {root}")
        if (root/"frames.csv").exists():
            raise ValueError("Select the dataset folder, not an individual session.")
        jobs = plan(root, args.minimum_seconds)
        if not jobs:
            if args.yes: print("No sessions require splitting.", flush=True)
            else: messagebox.showinfo("Equalize dataset", "No sessions require splitting.")
            return
        if not args.yes and not messagebox.askyesno("Equalize dataset",
            f"Split {len(jobs)} recordings into {sum(j[3] for j in jobs)} sessions? "
            "Stop recording and training first. Originals will be backed up beside the dataset. "
            "Start a new training run after splitting."):
            return
        backup = Path(tempfile.mkdtemp(prefix=root.name+"-originals-", dir=root.parent))
        for folder, fields, rows, count in jobs:
            destination = backup / folder.parent.relative_to(root)
            destination.mkdir(parents=True, exist_ok=True)
            split(folder, fields, rows, count, destination, args.minimum_seconds)
        if args.yes: print(f"Completed. Originals: {backup}", flush=True)
        else: messagebox.showinfo("Equalize dataset", f"Completed. Originals: {backup}")
    except Exception as exc:
        if args.yes:
            print("ERROR: " + str(exc), flush=True)
            raise
        else: messagebox.showerror("Equalize dataset", str(exc))
    finally:
        if ui is not None: ui.destroy()


if __name__ == "__main__":
    main()
