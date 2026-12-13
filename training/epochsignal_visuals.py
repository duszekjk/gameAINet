"""Build compact EpochSignal training charts and qualitative comparison images."""
import csv
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def comparison(preview_dir, epoch):
    """Two rows (train/val), three columns (input/prediction/difference)."""
    rows = []
    for split in ("train", "val"):
        predictions = sorted(preview_dir.glob(f"epoch_{epoch:04d}_{split}_*_predicted.png"))
        if not predictions:
            continue
        base = str(predictions[0]).removesuffix("_predicted.png")
        paths = [Path(base + "_" + name + ".png") for name in ("input", "predicted", "difference")]
        if not all(p.is_file() for p in paths):
            continue
        rows.append((split, paths))
    if not rows:
        return None
    size, label_height, gap = 320, 32, 8
    width = 3 * size + 4 * gap
    height = len(rows) * (size + label_height + gap) + gap
    canvas = Image.new("RGB", (width, height), "#171b24")
    draw = ImageDraw.Draw(canvas)
    for row_index, (split, paths) in enumerate(rows):
        y = gap + row_index * (size + label_height + gap)
        for column, (name, path) in enumerate(zip(("Input", "Prediction", "Difference"), paths)):
            x = gap + column * (size + gap)
            draw.text((x + 5, y + 7), f"{split.upper()}  ·  {name}", fill="white")
            with Image.open(path) as source:
                canvas.paste(source.convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
                             (x, y + label_height))
    output = preview_dir / f"epoch_{epoch:04d}_epochsignal_comparison.jpg"
    canvas.save(output, "JPEG", quality=86, optimize=True)
    return str(output)


def loss_plot(metrics_path, preview_dir, epoch):
    """Plot loss history using Pillow (already required by the trainer)."""
    if not metrics_path.is_file():
        return None
    with metrics_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    series = []
    for key, label, color in (
        ("train_loss", "Train loss", "#60a5fa"),
        ("val_loss", "Validation loss", "#fb923c"),
        ("train_unweighted_mse", "Train MSE", "#34d399"),
        ("val_unweighted_mse", "Validation MSE", "#c084fc"),
    ):
        points = []
        for row in rows:
            try:
                x, y = float(row["epoch"]), float(row[key])
                if math.isfinite(x) and math.isfinite(y):
                    points.append((x, y))
            except (KeyError, ValueError, TypeError):
                continue
        if points:
            series.append((label, color, points))
    if not series:
        return None
    width, height = 1080, 620
    left, top, right, bottom = 105, 85, 1040, 530
    image = Image.new("RGB", (width, height), "#171b24")
    draw = ImageDraw.Draw(image)
    draw.text((left, 24), "Training and validation history", fill="white")
    xs = [x for _, _, points in series for x, _ in points]
    ys = [y for _, _, points in series for _, y in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax <= xmin:
        xmin -= 0.5
        xmax += 0.5
    if ymax <= ymin:
        padding = max(abs(ymin) * 0.1, 0.001)
        ymin -= padding
        ymax += padding
    def xy(x, y):
        return (round(left + (x - xmin) / (xmax - xmin) * (right - left)),
                round(bottom - (y - ymin) / (ymax - ymin) * (bottom - top)))
    for tick in range(6):
        y = ymin + (ymax - ymin) * tick / 5
        py = xy(xmin, y)[1]
        draw.line((left, py, right, py), fill="#343b49", width=1)
        draw.text((8, py - 7), f"{y:.4g}", fill="#cbd5e1")
    for tick in range(6):
        x = xmin + (xmax - xmin) * tick / 5
        px = xy(x, ymin)[0]
        draw.line((px, top, px, bottom), fill="#343b49", width=1)
        draw.text((px - 14, bottom + 12), f"{x:.0f}", fill="#cbd5e1")
    for index, (label, color, points) in enumerate(series):
        ordered = sorted(points)
        pixels = [xy(x, y) for x, y in ordered]
        if len(pixels) > 1:
            draw.line(pixels, fill=color, width=3)
        for px, py in pixels:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
        draw.text((left + (index % 2) * 290, height - 66 + (index // 2) * 20),
                  label, fill=color)
    output = preview_dir / f"epoch_{epoch:04d}_epochsignal_losses.png"
    image.save(output, optimize=True)
    return str(output)
