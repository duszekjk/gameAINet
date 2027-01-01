"""Single-frame, next-screenshot keyboard-state classifier."""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import threading

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

BACKBONES = dict(mobilenet="mobilenet_v3_small", mobilenet_large="mobilenet_v3_large",
                 resnet18="resnet18", resnet34="resnet34", resnet50="resnet50",
                 resnet101="resnet101", efficientnet="efficientnet_b0",
                 efficientnet_b2="efficientnet_b2", efficientnet_b3="efficientnet_b3",
                 efficientnet_b4="efficientnet_b4")

def emit(kind, **kwargs):
    print(json.dumps(dict(kind=kind, **kwargs), allow_nan=False), flush=True)

def device():
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")

def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def held(row):
    return {int(k.strip()) for k in (row.get("held_keys") or "").replace("|", ";").split(";") if k.strip()}

def prepare(root, selected_keys=None, exclusive=False, force_key=False):
    resolved = {}
    press_counts = {}
    train, val = [], []
    explicit = any((root / n).is_dir() for n in ("val", "validation"))
    for csv_path in sorted(root.rglob("frames.csv")):
        session = csv_path.parent
        events = session / "events.csv"
        if not events.is_file():
            continue
        event_rows = read_rows(events)
        if not any(e.get("type") in ("key_down", "key_up") for e in event_rows):
            continue
        frames = sorted(read_rows(csv_path), key=lambda r: float(r["t"]))
        if not frames or "held_keys" not in frames[0]:
            continue
        cutoff = 0.
        meta = session / "metadata.json"
        if meta.is_file():
            cutoff = float(json.loads(meta.read_text()).get("correction", {}).get("context_only_until_seconds") or 0)
        pairs = []
        presses = sorted((float(e["t"]), i, int(float(e["keycode"]))) for i,e in enumerate(event_rows) if e.get("type") == "key_down" and float(e.get("autorepeat") or 0) == 0)
        last_press = {}
        press_index = 0
        for current, following in zip(frames, frames[1:]):
            if float(current["t"]) < cutoff or float(following["t"]) <= float(current["t"]):
                continue
            path = session / current.get("file", "")
            next_path = session / following.get("file", "")
            if path.is_file() and next_path.is_file():
                target_time = float(following["t"])
                while press_index < len(presses) and presses[press_index][0] <= target_time:
                    t, order, key = presses[press_index]
                    last_press[key] = (t, order)
                    press_index += 1
                keys_held = held(following)
                if exclusive:
                    resolved[path] = {k:last_press[k] for k in keys_held if k in last_press}
                pairs.append((path, keys_held))
        if not (explicit and session.relative_to(root).parts[:1] in [("val",), ("validation",)]):
            limit = float("inf") if explicit or len(pairs)<3 else float(frames[0]["t"])
            if not explicit and len(pairs)>=3:
                split_index = max(1,min(len(pairs)-1,int(len(pairs)*.9)))
                # Use the timestamp of the last training input, not validation events.
                by_path = {session / f["file"]:float(f["t"]) for f in frames if f.get("file")}
                limit = by_path[pairs[split_index-1][0]]
            for e in event_rows:
                if e.get("type")=="key_down" and float(e.get("autorepeat") or 0)==0 and cutoff<=float(e["t"])<=limit:
                    key=int(float(e["keycode"]))
                    press_counts[key]=press_counts.get(key,0)+1
        if explicit:
            target = val if session.relative_to(root).parts[:1] in [("val",), ("validation",)] else train
            target.extend(pairs)
        elif len(pairs) >= 3:
            split = max(1, min(len(pairs)-1, int(len(pairs)*.9)))
            train.extend(pairs[:split])
            val.extend(pairs[split:])
        else:
            train.extend(pairs)
    if not train or not val:
        raise ValueError("Need labeled training and validation frames (at least three pairs in a session, or explicit val/validation).")
    observed = sorted(set().union(*(s for _, s in train)))
    total_presses = sum(press_counts.values())
    keys = [k for k in observed if selected_keys is None or k in selected_keys]
    emit("vocabulary", keys=keys, excluded=[k for k in observed if k not in keys], frequencies={str(k):100*press_counts.get(k,0)/max(1,total_presses) for k in observed})
    if not keys:
        raise ValueError("No held keyboard keys in training targets.")
    unknown = set().union(*(s for _, s in val)) - set(keys)
    if unknown:
        emit("info", message=f"Validation-only keys ignored: {sorted(unknown)}")
    if exclusive:
        def filter_split(pairs, name):
            result = []
            empty = overlap = ambiguous = 0
            for path, state in pairs:
                state = state & set(keys)
                if len(state) > 1:
                    times = resolved.get(path, {})
                    if not state.issubset(times):
                        ambiguous += 1
                        continue
                    state = {max(state, key=times.__getitem__)}
                    overlap += 1
                if force_key and not state:
                    empty += 1
                    continue
                result.append((path, state))
            emit("info", message=f"{name}: resolved {overlap} overlapping targets, discarded {ambiguous} ambiguous and {empty} idle targets; retained {len(result)}/{len(pairs)}")
            return result
        train = filter_split(train, "Training")
        val = filter_split(val, "Validation")
        if not train or not val:
            raise ValueError("Exclusive filtering left an empty training or validation split")
    return train, val, keys

class RandomSharpness:
    def __init__(self, amount):
        self.amount = amount
    def __call__(self, image):
        return transforms.functional.adjust_sharpness(image, random.uniform(1, 1 + self.amount))


def transform(pretrained, augmentation=None):
    steps = [transforms.Resize((224,224))]
    if augmentation is not None:
        steps.append(transforms.ColorJitter(brightness=augmentation.brightness, contrast=augmentation.contrast, saturation=augmentation.saturation, hue=augmentation.hue))
        if augmentation.sharpness > 0:
            steps.append(RandomSharpness(augmentation.sharpness))
    steps.append(transforms.ToTensor())
    if pretrained:
        steps.append(transforms.Normalize((.485,.456,.406),(.229,.224,.225)))
    return transforms.Compose(steps)

class ImageCache:
    """Bounded shared cache of resized RGB bytes, before random augmentation."""
    def __init__(self, gib):
        self.limit = int(gib * 1024**3)
        self.used = 0
        self.images = {}
        self.lock = threading.Lock()

    def get(self, path):
        with self.lock:
            data = self.images.get(path)
        if data is None:
            with Image.open(path) as image:
                data = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR).tobytes()
            with self.lock:
                if path not in self.images and self.used + len(data) + 256 <= self.limit:
                    self.images[path] = data
                    self.used += len(data) + 256
        return Image.frombytes("RGB", (224, 224), data)


def prefetched(loader, workers, steps):
    if steps == 0:
        yield from loader
        return
    # DataLoader batches are indexed in the main thread; worker threads load
    # individual batches concurrently without duplicating the image cache.
    dataset = loader.dataset
    def load(indices):
        return torch.utils.data.default_collate([dataset[i] for i in indices])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for indices in loader.batch_sampler:
            pending.append(pool.submit(load, indices))
            if len(pending) >= steps:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


class Frames(Dataset):
    def __init__(self, pairs, keys, pretrained, flip=0, pair=None, augmentation=None, cache=None):
        self.cache = cache
        self.flip, self.flip_pair = flip, pair
        self.pairs, self.keys, self.transform = pairs, keys, transform(pretrained, augmentation)
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, i):
        path, states = self.pairs[i]
        if self.cache is not None:
            x = self.transform(self.cache.get(path))
        else:
            with Image.open(path) as image:
                x = self.transform(image.convert("RGB"))
        y = torch.tensor([float(k in states) for k in self.keys])
        if self.flip_pair is not None and random.random() < self.flip:
            x = x.flip(-1)
            a,b = self.flip_pair
            y[a],y[b] = y[b].clone(),y[a].clone()
        return x,y

def build(backbone, count, pretrained=False, freeze=False):
    factory = getattr(models, BACKBONES[backbone])
    weights = models.get_model_weights(factory).DEFAULT if pretrained else None
    if weights is not None:
        # Distinguish an uncached torchvision download from an idle training loop.
        # This is particularly important for large ResNet weights on macOS.
        from urllib.parse import urlparse
        cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
        if cached.is_file():
            emit("info", message=f"{backbone}: loading pretrained weights from {cached} ({cached.stat().st_size / 1048576:.1f} MiB)")
        else:
            emit("info", message=f"{backbone}: pretrained weights missing from cache; torchvision will download {weights.url}. No epoch progress until the download completes.")
    emit("info", message=f"{backbone}: constructing network architecture")
    net = factory(weights=weights)
    emit("info", message=f"{backbone}: model constructed; configuring classifier")
    if freeze:
        for p in net.parameters():
            p.requires_grad_(False)
    if backbone.startswith("resnet"):
        net.fc = nn.Linear(net.fc.in_features, count)
        head = net.fc
    else:
        dim = net.classifier[0].in_features if backbone.startswith("mobilenet") else net.classifier[-1].in_features
        net.classifier = nn.Linear(dim, count)
        head = net.classifier
    return net, head

def balance_plan(pairs, keys, top_n):
    selected = set(keys)
    counts = dict.fromkeys(keys, 0)
    situations = []
    for _, held_keys in pairs:
        active = held_keys & selected
        situation = tuple(sorted(active)) if active else (None,)
        situations.append(situation)
        for key in active:
            counts[key] += 1
    common = sorted((n for n in counts.values() if n > 0), reverse=True)[:top_n]
    cap = max(1, round(sum(common) / len(common))) if common else len(pairs)
    return situations, counts, cap

def balanced_indices(situations, counts, cap, rng):
    # Prioritize frames containing rare keys, then randomly fill remaining capacity.
    # A simultaneous press consumes capacity for every selected key it contains.
    order = list(range(len(situations)))
    rng.shuffle(order)
    order.sort(key=lambda i: min(counts.get(k, len(situations)) for k in situations[i]))
    used = {}
    keep = []
    for i in order:
        labels = situations[i]
        # Preserve rare keys even if they co-occur with an already saturated key.
        rare = any(k is not None and counts[k] <= cap for k in labels)
        if rare or all(used.get(k, 0) < cap for k in labels):
            keep.append(i)
            for k in labels:
                used[k] = used.get(k, 0) + 1
    rng.shuffle(keep)
    return keep, used

def cap_control_samples(pairs, keys, cap, seed):
    """Random removal, preferring single-key frames for the first two draws."""
    if cap <= 0:
        return pairs
    rng = random.Random(seed)
    vocabulary = set(keys)
    states = [s & vocabulary for _, s in pairs]
    pools = {k: set() for k in keys}
    for i, state in enumerate(states):
        for k in state:
            pools[k].add(i)
    removed = set()
    for k in sorted(keys):
        # Dense candidate list with lazy removal of previously excluded frames.
        candidates = sorted(pools[k])
        while len(pools[k]) > cap:
            for attempt in range(3):
                while True:
                    i = rng.choice(candidates)
                    if i not in removed:
                        break
                if len(states[i]) == 1 or attempt == 2:
                    break
            removed.add(i)
            for active in states[i]:
                pools[active].remove(i)
    return [pair for i, pair in enumerate(pairs) if i not in removed]

from epochsignal import add_monitor_arguments, monitored_classifier, report_classifier_epoch
import time

@monitored_classifier
def train(args):
    pairs, validation, keys = prepare(Path(args.dataset), None if args.keys is None else {int(k) for k in args.keys.split(',') if k.strip()}, exclusive=args.single_action, force_key=args.force_key)
    single = args.single_action
    include_none = not args.force_key
    if args.force_key and not single:
        raise ValueError("--force-key requires --single-action")
    if single and any(len(s & set(keys)) > 1 for _, s in pairs + validation):
        raise ValueError("Exclusive mode requires at most one selected key per frame")
    if single and not include_none:
        pairs = [(p,s) for p,s in pairs if s & set(keys)]
        validation = [(p,s) for p,s in validation if s & set(keys)]
        if not pairs or not validation:
            raise ValueError("Forced-key mode requires active-key frames in both splits")
    pairs = cap_control_samples(pairs, keys, args.max_control_samples, args.seed)
    if not pairs:
        raise ValueError('Control cap removed all training samples')
    offset = int(single and include_none)
    out = Path(args.output) / "simple"
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels.json").write_text(json.dumps({"keys":keys,"train":[[str(p),sorted(s)] for p,s in pairs],"validation":[[str(p),sorted(s)] for p,s in validation]}))
    emit("info", message=f"{len(pairs)} training pairs, {len(validation)} validation pairs, keys {keys}")
    situations, counts, cap = balance_plan(pairs, keys, args.balance_top)
    if args.balance:
        val_situations, val_counts, val_cap = balance_plan(validation, keys, args.balance_top)
        val_indices, val_used = balanced_indices(val_situations, val_counts, val_cap, random.Random(args.seed))
        original_val_count = len(validation)
        validation = [validation[i] for i in sorted(val_indices)]
        (out / "balanced_validation.json").write_text(json.dumps({
            "seed": args.seed, "keys": keys, "top": args.balance_top, "cap": val_cap,
            "original_count": original_val_count,
            "validation": [[str(p), sorted(s & set(keys))] for p,s in validation]
        }))
        emit("info", message=f"Fixed balanced validation: {len(validation)}/{original_val_count} frames, target cap {val_cap}, no-key frames {val_used.get(None,0)}")
    else:
        (out / "balanced_validation.json").unlink(missing_ok=True)

    if args.balance:
        indices, used = balanced_indices(situations, counts, cap, random.Random(args.seed))
        emit("info", message=f"Balancing: target cap {cap}, {len(indices)}/{len(pairs)} training frames retained; rare-key co-occurrences may exceed cap.")
    if args.command == "prepare":
        emit("done", message="Next-frame labels prepared")
        return
    if args.freeze and not args.pretrained:
        raise ValueError("Freezing requires pretrained weights.")
    single = args.single_action
    if single and any(len(s & set(keys)) > 1 for _, s in pairs + validation):
        raise ValueError("Single-action mode requires at most one selected key per frame. Disable single-action mode or correct overlapping labels.")
    d = device()
    if args.backbone.startswith("resnet"):
        # A silent first-epoch stall on ResNet is hard to distinguish from an
        # uncached weight download or backend deadlock. Dump the Python threads
        # once when initialization / the first forward pass takes unusually long.
        import faulthandler
        faulthandler.dump_traceback_later(90, repeat=False, file=sys.stderr)
        emit("info", message="ResNet startup watchdog enabled: stack traces will be logged if the first batch stalls for 90 s.")
    emit("info", message=f"Initializing {args.backbone} (pretrained={args.pretrained}) on {d}…")
    build_start = time.perf_counter()
    net, head = build(args.backbone, len(keys) + offset, args.pretrained, args.freeze)
    emit("info", message=f"Model instantiated in {time.perf_counter()-build_start:.1f}s; moving to {d}…")
    net.to(d)
    emit("info", message=f"Model on {d}; initializing optimizer…")
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=args.lr)
    emit("info", message="Optimizer initialized; preparing first epoch…")
    criterion = nn.CrossEntropyLoss() if single else nn.BCEWithLogitsLoss()
    pair = None
    if args.horizontal_flip:
        if args.flip_left == args.flip_right or args.flip_left not in keys or args.flip_right not in keys:
            raise ValueError('Horizontal flip requires two distinct selected directional keys')
        pair = (keys.index(args.flip_left), keys.index(args.flip_right))
    train_data = Frames(pairs, keys, args.pretrained, args.horizontal_flip, pair, args if args.color_augmentation else None, ImageCache(args.training_cache_gib) if args.training_cache_gib else None)
    # Resolve each input screenshot to its next-frame target timestamp.
    validation_times = {}
    for session in {p.parent.parent if (p.parent.parent / "frames.csv").is_file() else p.parent for p,_ in validation}:
        frames = sorted(read_rows(session / "frames.csv"), key=lambda row: float(row["t"]))
        for current, following in zip(frames, frames[1:]):
            validation_times[session / current["file"]] = (str(session), float(following["t"]))
    val_loader = DataLoader(Frames(validation, keys, args.pretrained, cache=ImageCache(args.validation_cache_gib) if args.validation_cache_gib else None), batch_size=args.batch, shuffle=False)
    best = math.inf
    start_epoch = 0
    checkpoint = out / "latest.pt" if args.resume else Path(args.init_checkpoint) if args.init_checkpoint else None
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved.get("mode") != "simple" or saved.get("keys") != keys or saved.get("backbone") != args.backbone or saved.get("pretrained") != args.pretrained or saved.get("single_action", False) != single or (single and saved.get("include_none", True) != include_none):
            raise ValueError("Checkpoint configuration does not match this training run")
        net.load_state_dict(saved["model"])
        if args.resume:
            if "optimizer" not in saved or "epoch" not in saved:
                raise ValueError("Checkpoint has no optimizer/epoch state; use initialization instead")
            opt.load_state_dict(saved["optimizer"])
            for group in opt.param_groups:
                group["lr"] = args.lr
            start_epoch = saved["epoch"]
            best = saved.get("best_loss", float("inf"))
    end_epoch = start_epoch + args.epochs
    args.reported_epoch = start_epoch
    if args.monitor is not None:
        args.monitor.target_epochs = end_epoch
        args.monitor.update(start_epoch, {}, status="running")

    for epoch in range(start_epoch+1,end_epoch+1):
        epoch_started = time.perf_counter()
        emit("info", message=f"Epoch {epoch}: preparing training batches ({args.prefetch_workers} prefetch workers, {args.prefetch_steps} queued batches)…")
        if args.balance:
            indices, used = balanced_indices(situations, counts, cap, random.Random(args.seed + epoch))
            epoch_data = torch.utils.data.Subset(train_data, indices)
            emit("info", message=f"Epoch {epoch}: balanced training subset {len(indices)}/{len(pairs)} frames, target cap {cap}, no-key frames {used.get(None,0)}")
        else:
            epoch_data = train_data
        loaders = [DataLoader(epoch_data, batch_size=args.batch, shuffle=True, generator=torch.Generator().manual_seed(args.seed + epoch)), val_loader]
        results = []
        distributions = {}
        for i, loader in enumerate(loaders):
            net.train(i==0)
            if args.freeze and i==0:
                net.eval()
                head.train()
            loss_sum = correct = total = 0
            probability_error = 0.0
            validation_predictions, validation_targets = [], []
            actual = torch.zeros(len(keys))
            predicted = torch.zeros(len(keys))
            with torch.set_grad_enabled(i==0):
                for step,(x,y) in enumerate(prefetched(loader, args.prefetch_workers, args.prefetch_steps),1):
                    if step == 1:
                        emit("info", message=f"Epoch {epoch}: first {'training' if i == 0 else 'validation'} batch decoded; transferring to {d}…")
                    x,y = x.to(d),y.to(d)
                    if step == 1:
                        emit("info", message=f"Epoch {epoch}: first {'training' if i == 0 else 'validation'} batch transferred; starting forward pass…")
                    if i==0: opt.zero_grad(set_to_none=True)
                    logits = net(x)
                    if step == 1:
                        if i == 0 and args.backbone.startswith("resnet"):
                            faulthandler.cancel_dump_traceback_later()
                        emit("info", message=f"Epoch {epoch}: first {'training' if i == 0 else 'validation'} forward pass completed; computing loss…")
                    if single:
                        target = torch.where(y.any(dim=1), y.argmax(dim=1)+1, 0) if include_none else y.argmax(dim=1)
                        loss = criterion(logits,target)
                        prediction = torch.nn.functional.one_hot(logits.argmax(dim=1), len(keys)+offset)[:,offset:].bool()
                    else:
                        loss = criterion(logits,y)
                        prediction = logits.detach() >= 0
                    if i==0:
                        loss.backward()
                        opt.step()
                    probabilities = logits.detach().softmax(dim=1)[:,offset:] if single else logits.detach().sigmoid()
                    probability_error += float((probabilities-y).abs().sum())
                    if i==1:
                        validation_predictions.append(prediction.detach().cpu().numpy())
                        validation_targets.append(y.detach().cpu().numpy())
                    loss_sum += float(loss.detach())*len(x)
                    correct += int((prediction == (y>=.5)).all(dim=1).sum())
                    total += len(y)
                    actual += y.detach().sum(0).cpu()
                    predicted += prediction.sum(0).cpu()
                    if step == 1 or step % 10 == 0 or step == len(loader):
                        emit("batch",epoch=epoch,phase="train" if i==0 else "val",completed=step,total=len(loader))
            from common_metrics import record_metrics
            temporal = None
            if i==1:
                import numpy as np
                from common_metrics import temporal_keyboard_accuracy
                locations = [validation_times[p] for p,_ in validation]
                temporal = temporal_keyboard_accuracy(np.concatenate(validation_predictions), np.concatenate(validation_targets), [x[1] for x in locations], [x[0] for x in locations])
            record_metrics(out, epoch, 'train' if i==0 else 'validation', emit, keyboard_mae=probability_error/(total*len(keys)), temporal_keyboard_accuracy=temporal)
            results.append((loss_sum/len(loader.dataset),correct/total))
            split = "train" if i==0 else "validation"
            distributions[split+"_recorded"] = (actual*100/len(loader.dataset)).tolist()
            distributions[split+"_predicted"] = (predicted*100/len(loader.dataset)).tolist()
        state = dict(mode="simple",schema=1,backbone=args.backbone,keys=keys,pretrained=args.pretrained,single_action=single,include_none=include_none,model=net.state_dict())
        state.update(optimizer=opt.state_dict(), epoch=epoch, best_loss=min(best, results[1][0]))
        temporary = out / "latest.pt.tmp"
        torch.save(state, temporary)
        temporary.replace(out / "latest.pt")
        if results[1][0]<best:
            best=results[1][0]
            torch.save(state,out/"best.pt")
        with (out / "metrics.csv").open("a" if epoch > 1 else "w") as stream:
            writer = csv.writer(stream)
            if epoch == 1:
                writer.writerow(("epoch", "train_loss", "val_loss", "val_accuracy"))
            writer.writerow((epoch, results[0][0], results[1][0], results[1][1]))
        report_classifier_epoch(args, out, epoch, results[0][0], results[1][0], results[1][1], time.perf_counter()-epoch_started)
        emit("distribution",keys=keys,series=distributions)
        emit("epoch",epoch=epoch,total=end_epoch,train_loss=results[0][0],val_loss=results[1][0],accuracy=results[1][1])

def worker(state, threshold, exclusive=False, force_key=False):
    from speed_ocr import load_region, read_speed
    regions = {}
    d=device()
    single = state.get("single_action", False)
    offset = int(single and state.get("include_none", True))
    net,_=build(state["backbone"],len(state["keys"])+offset)
    net.load_state_dict(state["model"])
    net.to(d).eval()
    convert=transform(state["pretrained"])
    emit("ready",mouse_mode="disabled", keys=state["keys"])
    from speed_ocr import TemporalSpeedFilter
    speed_filter = TemporalSpeedFilter()
    filter_session = None
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if request.get("kind")=="reset":
                speed_filter = TemporalSpeedFilter()
                filter_session = None
                emit("reset")
                continue
            speed = None
            session = request.get("speed_session", "")
            with Image.open(request["image"]) as image:
                rgb = image.convert("RGB")
                if session:
                    try:
                        if session not in regions: regions[session] = load_region(Path(session))
                        speed = read_speed(np.asarray(rgb), regions[session])
                    except Exception as error:
                        print(f"Speed OCR failed: {error}", file=sys.stderr, flush=True)
                x=convert(rgb).unsqueeze(0).to(d)
            current_session = request.get("speed_session")
            if current_session != filter_session:
                speed_filter = TemporalSpeedFilter()
                filter_session = current_session
            raw_speed = speed
            speed = speed_filter.update(speed) if current_session else None
            with torch.inference_mode():
                logits=net(x)[0]
                if single:
                    scores=logits.softmax(dim=0)
                    winner=int(scores.argmax())
                    probs=scores[offset:].cpu().tolist()
                else:
                    probs=logits.sigmoid().cpu().tolist()
            if exclusive and (force_key or not single):
                selected = max(range(len(probs)), key=probs.__getitem__)
                desired = {state["keys"][selected]} if force_key or probs[selected]>=threshold else set()
            else:
                desired = None
            held_keys={int(k) for k in request.get("held_keys",[])}
            actions=[]
            selected_keys=[]
            for index,(key,p) in enumerate(zip(state["keys"],probs),offset):
                down=key in desired if desired is not None else (index==winner if single else p>=threshold)
                if down: selected_keys.append(key)
                if down != (key in held_keys):
                    actions.append(dict(kind="key",code=key,down=down,delay=0.,confidence=p if down else 1-p))
            actions.sort(key=lambda action: action["down"])
            emit("prediction",actions=actions,speed_kmh=speed,speed_status="OCR valid" if speed is not None else "Speed unavailable",desired_keys=selected_keys, no_key_probability=float(scores[0]) if single and offset else None, key_thresholds={str(k):threshold for k in state["keys"]} if not single or (exclusive and force_key) else None,key_probabilities={str(k):p for k,p in zip(state["keys"],probs)})
        except Exception as e:
            emit("error",message=str(e))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["prepare","train"])
    p.add_argument("--dataset",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--backbone",choices=BACKBONES,default="mobilenet")
    p.add_argument("--pretrained",action="store_true")
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--keys", default=None, help="Comma-separated selected keyboard codes; omitted means all observed keys")
    p.add_argument("--single-action", action="store_true")
    p.add_argument("--force-key", action="store_true")
    p.add_argument("--balance", action="store_true")
    p.add_argument("--max-control-samples", type=int, default=0)
    p.add_argument("--balance-top", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--init-checkpoint', default='')
    p.add_argument('--prefetch-workers', type=int, default=2)
    p.add_argument('--prefetch-steps', type=int, default=4)
    p.add_argument('--training-cache-gib', type=float, default=0)
    p.add_argument('--validation-cache-gib', type=float, default=0)
    p.add_argument('--color-augmentation', action='store_true')
    p.add_argument('--brightness', type=float, default=.2)
    p.add_argument('--contrast', type=float, default=.2)
    p.add_argument('--saturation', type=float, default=.2)
    p.add_argument('--sharpness', type=float, default=.25)
    p.add_argument('--hue', type=float, default=.02)
    p.add_argument('--horizontal-flip', type=float, default=0)
    p.add_argument('--flip-left', type=int)
    p.add_argument('--flip-right', type=int)
    add_monitor_arguments(p)
    args=p.parse_args()
    if not all(math.isfinite(v) and v >= 0 for v in (args.brightness, args.contrast, args.saturation, args.sharpness, args.hue)) or args.hue > .5: p.error('Invalid color augmentation range')
    if not 0 <= args.horizontal_flip <= 1: p.error('Invalid horizontal flip probability')
    if args.prefetch_workers < 1 or args.prefetch_steps < 0 or not all(math.isfinite(v) and v >= 0 for v in (args.training_cache_gib, args.validation_cache_gib)): p.error('Invalid prefetch or cache settings')
    if args.max_control_samples < 0: p.error("max-control-samples must be nonnegative")
    if args.balance_top < 1: p.error("balance-top must be positive")
    if min(args.epochs,args.batch,args.lr)<=0: p.error("Positive epochs, batch and learning rate required")
    try:
        train(args)
    except Exception as e:
        emit("error",message=str(e))
        raise
