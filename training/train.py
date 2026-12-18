#!/usr/bin/env python3
"""GameAINet sequence imitation trainer. Requires torch, torchvision, pillow."""
import argparse, csv, json, math, random, sys, time, threading, os, uuid, statistics, gc, tracemalloc
from pathlib import Path
from speed_ocr import load_region, read_speed, speed_features
from epochsignal import EpochSignalUploader
from epochsignal_visuals import comparison as epochsignal_comparison, loss_plot as epochsignal_loss_plot
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import get_model_weights
from torchvision.models import (mobilenet_v3_small, mobilenet_v3_large, resnet18, resnet34, resnet50, resnet101, efficientnet_b0, efficientnet_b2, efficientnet_b3, efficientnet_b4)

def macos_memory_footprint():
    """Mach TASK_VM_INFO physical footprint (Activity Monitor's Memory metric)."""
    import sys
    if sys.platform != "darwin":
        return None
    try:
        import ctypes
        lib=ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        # TASK_VM_INFO_REV1: 18 preceding uint64 slots, then phys_footprint.
        # Allocate extra space for newer kernel revisions, request only REV1.
        values=(ctypes.c_uint64*64)()
        count=ctypes.c_uint32(38)  # 19 x 64-bit values, in 32-bit words
        port=ctypes.c_uint32.in_dll(lib,"mach_task_self_").value
        lib.task_info.argtypes=[ctypes.c_uint32,ctypes.c_int,
                                ctypes.POINTER(ctypes.c_int32),ctypes.POINTER(ctypes.c_uint32)]
        lib.task_info.restype=ctypes.c_int
        status=lib.task_info(port,22,ctypes.cast(values,ctypes.POINTER(ctypes.c_int32)),ctypes.byref(count))
        if status==0 and count.value>=38:
            return int(values[18])
    except (OSError,ValueError,AttributeError):
        pass
    return None

def memory_diagnostics(model):
    """Report process and MPS memory separately from the image-cache counters."""
    import resource
    import platform
    stats={}
    footprint=macos_memory_footprint()
    stats["macos_phys_footprint_gib"]=round(footprint/1024**3,3) if footprint is not None else "unavailable"
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["process_peak_rss_gib"]=round(peak/(1024**3 if platform.system()=="Darwin" else 1024**2),2)
    try:
        import psutil
        stats["process_rss_gib"]=round(psutil.Process().memory_info().rss/1024**3,2)
    except ImportError:
        stats["process_rss_gib"]="unavailable (install psutil)"
    if torch.backends.mps.is_available():
        for name,fn in (("mps_tensor_gib","current_allocated_memory"),
                        ("mps_driver_gib","driver_allocated_memory"),
                        ("mps_recommended_max_gib","recommended_max_memory")):
            method=getattr(torch.mps,fn,None)
            if method is not None:
                try:
                    stats[name]=round(method()/1024**3,2)
                except (RuntimeError,NotImplementedError):
                    stats[name]="unavailable"
    # These are tensor payload sizes, not additive to process RSS or MPS driver totals.
    parameters=list(model.parameters())
    stats["model_parameters_gib"]=round(sum(p.numel()*p.element_size() for p in parameters)/1024**3,3)
    stats["model_gradients_gib"]=round(sum(p.grad.numel()*p.grad.element_size()
        for p in parameters if p.grad is not None)/1024**3,3)
    stats["model_buffers_gib"]=round(sum(b.numel()*b.element_size() for b in model.buffers())/1024**3,3)
    stats["model_parameter_count"]=sum(p.numel() for p in parameters)
    stats["encoder_feature_cache_entries"]=sum(len(cache) for cache in model.feature_cache.values())
    stats["encoder_feature_cache_gib"]=round(sum(
        tensor.numel()*tensor.element_size()
        for cache in model.feature_cache.values() for tensor in cache.values()
    )/1024**3,2)
    stats["python_gc_counts"]=list(gc.get_count())
    stats["python_gc_objects"]=len(gc.get_objects())
    if tracemalloc.is_tracing():
        current,peak=tracemalloc.get_traced_memory()
        stats["python_traced_current_gib"]=round(current/1024**3,4)
        stats["python_traced_peak_gib"]=round(peak/1024**3,4)
    return stats

def epoch_memory_audit(model,label):
    before=memory_diagnostics(model)
    collected=gc.collect()
    after=memory_diagnostics(model)
    keys=("macos_phys_footprint_gib","process_rss_gib","mps_tensor_gib",
          "mps_driver_gib","python_traced_current_gib","python_gc_objects")
    delta={key:round(after[key]-before[key],4) for key in keys
           if isinstance(before.get(key),(int,float)) and isinstance(after.get(key),(int,float))}
    return {"label":label,"gc_collected":collected,"before":before,"after":after,"delta":delta}

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def num(row, key, default=0.):
    try:
        value=float(row.get(key) or default)
        return value if math.isfinite(value) else default
    except (ValueError, TypeError): return default

def vocab_for(sessions):
    keys = set()
    for _, events, _ in sessions:
        for e in events:
            if e.get("type") in ("key_down", "key_up", "flags_changed") and e.get("keycode"):
                keys.add("k"+str(int(num(e,"keycode"))))
            if e.get("type") in ("mouse_down","mouse_up") and e.get("button") is not None and e.get("button") != "":
                keys.add("b"+str(int(num(e,"button"))))
    return ["PAD","UNK"] + sorted(keys)

def mouse_diagnostic(events):
    movements = [e for e in events if e.get("type") == "mouse_move"]
    if len(movements) < 10: return "insufficient movement data"
    cursor = sum(abs(num(e,"normalized_dx"))+abs(num(e,"normalized_dy")) for e in movements)
    raw = sum(abs(num(e,"normalized_raw_dx"))+abs(num(e,"normalized_raw_dy")) for e in movements)
    if raw > .01 and cursor < raw * .05: return "raw (cursor appears locked)"
    if cursor > .01: return "cursor or raw"
    return "insufficient movement data"

class Sessions(Dataset):
    def __init__(self, sessions, vocab, mouse_mode, image_size=224, horizon=30):
        self.items = []
        self.speed_cache = {}
        self.speed_regions = {}
        self.session_ranges = []
        self.vocab = {v:i for i,v in enumerate(vocab)}
        self.mouse_mode = mouse_mode
        self.image_size = image_size
        self.horizon = horizon
        self.future_targets = {}
        self.context_frames = {}
        self.has_controls = {}
        self.image_caches = {}
        self._cache_lock = threading.RLock()
        self.image_cache_limit = 25
        self.training_cache = {}
        self.training_cache_bytes = 0
        self.training_cache_limit = 0
        self.training_paths = set()
        # Persistent unaugmented dataset images, pinned across epochs.
        self.validation_paths = set()
        self.validation_cache = {}
        self.validation_cache_bytes = 0
        self.validation_cache_limit = 0
        self.cache_plans = {}
        self.image_cache_hits = 0
        self.image_cache_misses = 0
        self.disk_cache_enabled = True
        self.disk_cache_hits = 0
        self.disk_cache_misses = 0
        self.disk_cache_errors = 0
        self.disk_cache_decode_seconds = 0.0
        self.disk_cache_build_seconds = 0.0
        for root, events, frames in sessions:
            correction_cutoff = None
            metadata_file = root / "metadata.json"
            if metadata_file.is_file():
                try:
                    metadata = json.loads(metadata_file.read_text())
                    correction_cutoff = float(metadata.get("correction", {}).get("context_only_until_seconds"))
                    if not math.isfinite(correction_cutoff) or correction_cutoff < 0:
                        correction_cutoff = None
                except (ValueError, TypeError, OSError, json.JSONDecodeError):
                    correction_cutoff = None
            events.sort(key=lambda e:num(e,"t"))
            frames.sort(key=lambda e:num(e,"t"))
            # Ignore key-repeat events from existing recordings: they are not transitions.
            keyboard = [e for e in events if e.get("type") in ("key_down","key_up","mouse_down","mouse_up")
                        and not (e.get("type") == "key_down" and num(e,"autorepeat") != 0)]
            # Ignore newly observed keys/buttons absent from the checkpoint vocabulary.
            # Mouse movement remains usable regardless of action classes.
            keyboard = [e for e in keyboard if
                        (("k" if e["type"].startswith("key") else "b") +
                         str(int(num(e,"keycode" if e["type"].startswith("key") else "button")))) in self.vocab]
            mouse = [e for e in events if e.get("type")=="mouse_move"]
            first = len(self.items)
            controlled = any(e.get("type") in ("key_down","key_up","mouse_down","mouse_up","mouse_move") for e in events)
            # Precompute valid frame paths and timestamps once; history lookup is O(log N).
            valid_paths = [(root / f["file"] if f.get("file") and (root / f["file"]).is_file() else None) for f in frames]
            valid_indices = [i for i,path in enumerate(valid_paths) if path is not None]
            valid_times = [num(frames[i],"t") for i in valid_indices]
            keyboard_times = [num(e,"t") for e in keyboard]
            mouse_times = [num(e,"t") for e in mouse]
            frame_positions = []
            for i in range(1,len(frames)):
                if valid_paths[i] is not None and valid_paths[i-1] is not None:
                    self.items.append((root, frames[i-1], frames[i], keyboard, mouse, keyboard_times, mouse_times))
                    frame_positions.append(i)
                    self.has_controls[len(self.items)-1] = controlled and (correction_cutoff is None or num(frames[i],"t") >= correction_cutoff)
            if len(self.items) > first:
                group=list(range(first,len(self.items)))
                # Pre-takeover frames supply visual context only. The correction
                # starts a fresh recurrent stream with zero initial memory.
                if correction_cutoff is not None:
                    group=[index for index in group if num(self.items[index][2],"t") >= correction_cutoff]
                if group:
                    self.session_ranges.append(group)
                for pos,index in enumerate(group):
                    i=frame_positions[pos]
                    def older(seconds):
                        target=num(frames[i],"t")-seconds
                        position=bisect_right(valid_times,target)-1
                        return valid_paths[valid_indices[position]] if position>=0 else valid_paths[i-1]
                    def adjacent(back):
                        position=bisect_right(valid_indices,i)-1-back
                        return valid_paths[valid_indices[position]] if position>=0 else valid_paths[i-1]
                    # Twenty long-term samples, with linearly increasing gaps.
                    # Last sample is 180 seconds old; missing history is black.
                    long_paths=[]
                    for k in range(1,21):
                        target=num(frames[i],"t")-180.0*k*(k+1)/(20*21)
                        position=bisect_right(valid_times,target)-1
                        long_paths.append(valid_paths[valid_indices[position]] if position>=0 else None)
                    self.context_frames[index]=(adjacent(2),adjacent(3),tuple(long_paths))
                    self.future_targets[index]=[valid_paths[i+step] if i+step<len(frames) else None
                        for step in (3,6,9,12)]
    def image_pixels(self,path):
        key=str(path)
        # Persistent dataset images are pinned; only the small working cache is LRU.
        with self._cache_lock:
            key=str(path)
            if key in self.training_cache:
                self.image_cache_hits+=1
                return self.training_cache[key]
            if key in self.validation_cache:
                self.image_cache_hits+=1
                return self.validation_cache[key]
            session_key=str(path.parent.parent)
            cache=self.image_caches.setdefault(session_key,OrderedDict())
            cached=cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                self.image_cache_hits+=1
                return cached
        # Cache only the 224px image; resize smaller consumers on demand.
        # Versioned cache directory allows future resize changes without stale data.
        cache_path = path.parent.parent / ".gameainet-cache" / "224-bilinear-v1" / path.parent.name / (path.name + ".png")
        full = None
        if self.disk_cache_enabled:
            t0 = time.perf_counter()
            try:
                if cache_path.is_file() and cache_path.stat().st_mtime_ns >= path.stat().st_mtime_ns:
                    with Image.open(cache_path) as cached_image:
                        if cached_image.size == (self.image_size, self.image_size):
                            full = cached_image.convert("RGB")
                with self._cache_lock:
                    if full is None:
                        self.disk_cache_misses += 1
                    else:
                        self.disk_cache_hits += 1
                    self.disk_cache_decode_seconds += time.perf_counter() - t0
            except (OSError, ValueError):
                with self._cache_lock:
                    self.disk_cache_errors += 1
        if full is None:
            t0 = time.perf_counter()
            with Image.open(path) as im:
                full = im.convert("RGB").resize((self.image_size,self.image_size),Image.Resampling.BILINEAR)
            if self.disk_cache_enabled:
                temporary = None
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = cache_path.with_name(cache_path.name + "." + uuid.uuid4().hex + ".tmp")
                    full.save(temporary, format="PNG")
                    os.replace(temporary, cache_path)
                except OSError:
                    with self._cache_lock:
                        self.disk_cache_errors += 1
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
                with self._cache_lock:
                    self.disk_cache_build_seconds += time.perf_counter() - t0
        pixels=torch.frombuffer(bytearray(full.tobytes()),dtype=torch.uint8).reshape(
            self.image_size,self.image_size,3).permute(2,0,1).contiguous()
        with self._cache_lock:
            # Another worker may have populated the same path while decoding.
            if key in self.training_cache:
                self.image_cache_hits+=1
                return self.training_cache[key]
            if key in self.validation_cache:
                self.image_cache_hits+=1
                return self.validation_cache[key]
            cache=self.image_caches.setdefault(session_key,OrderedDict())
            if key in cache:
                cache.move_to_end(key)
                self.image_cache_hits+=1
                return cache[key]
            size=pixels.numel()*pixels.element_size()
            # Soft ceilings: permit the final image to cross the limit slightly.
            # Once full, never evict a dataset image or admit another one.
            if key in self.validation_paths and self.validation_cache_bytes<self.validation_cache_limit:
                self.validation_cache[key]=pixels
                self.validation_cache_bytes+=size
            elif key in self.training_paths and self.training_cache_bytes<self.training_cache_limit:
                self.training_cache[key]=pixels
                self.training_cache_bytes+=size
            cache[key]=pixels
            self.image_cache_misses+=1
            if len(cache)>self.image_cache_limit:
                cache.popitem(last=False)
            return pixels

    def image_tensor(self,path,size):
        pixels=self.image_pixels(path)
        if size!=self.image_size:
            return torch.nn.functional.interpolate(
                pixels.unsqueeze(0).float(),size=(size,size),mode="bilinear",
                align_corners=False).squeeze(0).div_(255.)
        return pixels.to(dtype=torch.float32).div_(255.)

    def clear_image_cache(self):
        self.image_caches.clear()

    def _session_paths(self,indices):
        """Unique images actually referenced by a partition of one recording."""
        paths=set()
        for index in indices:
            root,previous,current,*_=self.items[index]
            half2,half3,long_paths=self.context_frames[index]
            references=(root/previous["file"],root/current["file"],half2,half3,*long_paths)
            if self.future_targets.get(index):
                references+=tuple(self.future_targets[index])
            paths.update(str(path) for path in references if path is not None)
        return paths

    def _configure_session_cache(self,partitions,limit_gib,split):
        """Greedily pin longest fitting sessions; never evict their decoded images."""
        limit=int(limit_gib*1024**3)
        bytes_per_image=self.image_size*self.image_size*3
        candidates=[]
        for session_id,indices in enumerate(partitions):
            if not indices:
                continue
            paths=self._session_paths(indices)
            candidates.append((session_id,len(indices),paths,len(paths)*bytes_per_image))
        # Prefer longest recordings; when a recording does not fit, try the next.
        candidates.sort(key=lambda row:(-row[1],-row[3],row[0]))
        selected=set()
        selected_paths=set()
        estimated=0
        for session_id,frames,paths,size in candidates:
            additional=paths-selected_paths
            required=len(additional)*bytes_per_image
            if estimated+required<=limit:
                selected.add(session_id)
                selected_paths.update(additional)
                estimated+=required
        if split=="train":
            self.training_cache_limit=limit
            self.training_paths=selected_paths
        else:
            self.validation_cache_limit=limit
            self.validation_paths=selected_paths
        plan={"split":split,"budget_gib":round(limit/1024**3,3),
              "estimated_gib":round(estimated/1024**3,3),
              "selected_sessions":len(selected),"total_sessions":len(candidates),
              "selected_images":len(selected_paths),
              "selected":[{"session":session_id,"frames":frames,
                           "estimated_gib":round(size/1024**3,3)}
                          for session_id,frames,paths,size in candidates if session_id in selected]}
        self.cache_plans[split]=plan
        return plan

    def configure_session_caches(self,partitions,training_gib,validation_gib):
        train=[train for train,_ in partitions]
        val=[validation for _,validation in partitions]
        return (self._configure_session_cache(train,training_gib,"train"),
                self._configure_session_cache(val,validation_gib,"val"))

    def future_grid(self,index):
        images=[]
        for path in self.future_targets[index]:
            if path is None or not path.is_file():
                return None
            pixels=self.image_pixels(path)
            # PIL resize operates on the decoded uint8 buffer, then convert
            # directly into a torch tensor.
            small=Image.frombytes("RGB",(pixels.shape[2],pixels.shape[1]),
                                  pixels.permute(1,2,0).contiguous().numpy().tobytes()).resize(
                                      (32,32),Image.Resampling.BILINEAR)
            images.append(torch.tensor(bytearray(small.tobytes()),dtype=torch.uint8)
                          .reshape(32,32,3).permute(2,0,1).float().div_(255.))
        return torch.cat((torch.cat(images[:2],dim=2),torch.cat(images[2:],dim=2)),dim=1)
    def __len__(self): return len(self.items)
    def speed_for(self, root, path):
        from speed_ocr import correct_speed_sequence
        key = str(path)
        # Populate a complete chronological session once, before random access.
        with self._cache_lock:
            if key in self.speed_cache:
                return self.speed_cache[key]
            try:
                region = load_region(root)
            except (ValueError, OSError) as error:
                print(f"Speed configuration failed: {error}", file=sys.stderr)
                region = None
            with (root / "frames.csv").open(newline="", encoding="utf-8-sig") as file:
                rows = sorted(csv.DictReader(file), key=lambda row: num(row,"t"))
            paths = [root / row["file"] for row in rows if row.get("file")]
            from speed_ocr import OCR_VERSION
            import hashlib
            def stamp(frame):
                try:
                    stat = frame.stat()
                    return [str(frame.relative_to(root)), stat.st_size, stat.st_mtime_ns]
                except OSError:
                    return [str(frame), None, None]
            signature = hashlib.sha256(json.dumps([OCR_VERSION, region, [stamp(frame) for frame in paths]], sort_keys=True).encode()).hexdigest()
            cache_path = root / "speed_raw_cache.json"
            raw = None
            if region is not None:
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    if cached.get("signature") == signature and len(cached["values"]) == len(paths):
                        raw = cached["values"]
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            if raw is None:
                raw = []
                for frame in paths:
                    value = None
                    if region is not None:
                        try:
                            with Image.open(frame) as image:
                                value = read_speed(np.asarray(image.convert("RGB")), region)
                        except Exception:
                            pass
                    raw.append(value)
                if region is not None:
                    temporary = cache_path.with_name(cache_path.name + "." + uuid.uuid4().hex + ".tmp")
                    try:
                        temporary.write_text(json.dumps({"signature":signature,"values":raw}), encoding="utf-8")
                        temporary.replace(cache_path)
                    except OSError:
                        temporary.unlink(missing_ok=True)
            if region is not None and raw:
                valid = sum(value is not None for value in raw)
                quality = root / "speed_quality.json"
                temporary = quality.with_suffix(".json.tmp")
                temporary.write_text(json.dumps({"total":len(raw),"valid":valid,"needs_correction":valid*2<len(raw)}), encoding="utf-8")
                temporary.replace(quality)
            corrected = correct_speed_sequence(raw)
            for frame, value in zip(paths, corrected):
                self.speed_cache[str(frame)] = torch.from_numpy(speed_features(value))
            return self.speed_cache.get(key, torch.from_numpy(speed_features(None)))

    def __getitem__(self, index):
        root, previous, current, keyboard, mouse, keyboard_times, mouse_times = self.items[index]
        half2,half3,long_paths=self.context_frames[index]
        # Historical pixels are not needed: the model reads cached encoder features.
        context=[torch.empty(3,1,1),torch.empty(3,1,1),torch.empty(20,3,1,1)]
        t = num(current,"t")
        ki = bisect_right(keyboard_times,t)
        mi = bisect_right(mouse_times,t)
        history = keyboard[max(0,ki-20):ki]
        current_mouse = mouse[mi-1] if mi else {}
        history_vector = torch.zeros((20,4),dtype=torch.float32)
        for i,e in enumerate(history):
            history_vector[i] = torch.tensor([self.vocab.get(("k" if e["type"].startswith("key") else "b")+str(int(num(e,"keycode" if e["type"].startswith("key") else "button"))),1)/max(1,len(self.vocab)),
                                 float(e["type"].endswith("down")), max(-1.,(num(e,"t")-t)/10),1.])
        mouse_history=torch.zeros((20,4),dtype=torch.float32)
        for j,e in enumerate(mouse[max(0,mi-20):mi]):
            prefix="normalized_raw" if self.mouse_mode=="raw" else "normalized"
            mouse_history[j]=torch.tensor([num(e,prefix+"_dx"),num(e,prefix+"_dy"),max(-1.,(num(e,"t")-t)/10),1.])
        held = torch.zeros(len(self.vocab),dtype=torch.float32)
        for code in ((current.get("held_keys") or "") if self.has_controls[index] else "").replace("|",";").split(";"):
            if code and "k"+code in self.vocab: held[self.vocab.get("k"+code,1)] = 1.
        for code in ((current.get("held_mouse_buttons") or "") if self.has_controls[index] else "").replace("|",";").split(";"):
            if code and "b"+code in self.vocab: held[self.vocab.get("b"+code,1)] = 1.
        future_keys = keyboard[ki:ki+self.horizon]
        future_mouse = mouse[mi:mi+self.horizon]
        kt = torch.zeros(self.horizon,dtype=torch.int64)
        kup = torch.zeros(self.horizon,dtype=torch.float32)
        kid = torch.zeros(self.horizon,dtype=torch.int64)
        kd = torch.zeros(self.horizon,dtype=torch.float32)
        kmask = torch.zeros(self.horizon,dtype=torch.float32)
        previous_time=t
        for j,e in enumerate(future_keys):
            typ=e["type"]; kt[j]=1 if typ.startswith("key") else 2
            kup[j]=float(typ.endswith("down"))
            kid[j]=self.vocab.get(("k" if typ.startswith("key") else "b")+str(int(num(e,"keycode" if typ.startswith("key") else "button"))),1)
            kd[j]=min(10.,max(0.,num(e,"t")-previous_time)); previous_time=num(e,"t")
            kmask[j]=1
        mt=torch.zeros((self.horizon,3),dtype=torch.float32)
        mmask=torch.zeros(self.horizon,dtype=torch.float32)
        previous_time=t
        for j,e in enumerate(future_mouse):
            prefix="normalized_raw" if self.mouse_mode=="raw" else "normalized"
            mt[j]=torch.tensor([min(10.,max(0.,num(e,"t")-previous_time)),num(e,prefix+"_dx"),num(e,prefix+"_dy")])
            previous_time=num(e,"t"); mmask[j]=1
        return (torch.empty(3,1,1),self.image_tensor(root / current["file"],self.image_size),*context,history_vector.flatten(),
                held,torch.tensor([num(current_mouse,"normalized_x",0.5),num(current_mouse,"normalized_y",0.5)],dtype=torch.float32),
                kt,kid,kup,kd,kmask,
                mt,mmask,mouse_history.flatten(),self.speed_for(root, root / current["file"]))

class SequenceDataset(Dataset):
    """Contiguous within-session windows; never cross recording boundaries."""
    def __init__(self, base, indices, length):
        self.base = base
        allowed = set(indices)
        self.windows = []
        for group in base.session_ranges:
            for start in range(0, len(group), length):
                window = group[start:start+length]
                if len(window) >= 2 and all(i in allowed for i in window):
                    self.windows.append(window)
    def __len__(self): return len(self.windows)
    def __getitem__(self, index):
        rows = [self.base[i] for i in self.windows[index]]
        return tuple(torch.stack([row[j] for row in rows]) for j in range(len(rows[0])))


class Model(nn.Module):
    def __init__(self, backbone, vocab_size, horizon=30, pretrained=False, load_pretrained=False, visual_projection=True, unified_controls=True, fusion_width=4096, action_width=1024, summary_width=1024, speed_input=False, speed_output=False):
        super().__init__()
        self.architecture_widths={"fusion":fusion_width,"action":action_width,"summary":summary_width}
        encoders = {
            "mobilenet": mobilenet_v3_small,
            "mobilenet_large": mobilenet_v3_large,
            "resnet18": resnet18,
            "resnet34": resnet34,
            "resnet50": resnet50,
            "resnet101": resnet101,
            "efficientnet": efficientnet_b0,
            "efficientnet_b2": efficientnet_b2,
            "efficientnet_b3": efficientnet_b3,
            "efficientnet_b4": efficientnet_b4,
        }
        if backbone not in encoders:
            raise ValueError(f"Unknown image encoder: {backbone}")
        weights = get_model_weights(encoders[backbone]).DEFAULT if load_pretrained else None
        net = encoders[backbone](weights=weights)
        self.pretrained = pretrained
        if backbone.startswith("resnet"):
            dim = net.fc.in_features
            net.fc = nn.Identity()
        else:
            dim = net.classifier[0].in_features if backbone.startswith("mobilenet") else net.classifier[-1].in_features
            net.classifier = nn.Identity()
        self.encoder=net
        # All new backbones feed a common trainable 1280-feature interface.
        # Legacy checkpoints keep the original direct projections on resume.
        self.visual_projection=nn.Sequential(nn.Linear(dim,1280),nn.ReLU()) if visual_projection else nn.Identity()
        projected_dim=1280 if visual_projection else dim
        # Gentle hidden-layer regularization; dropout is inactive in eval/Play.
        # Keep the shared visual projection/cache deterministic.
        self.frame=nn.Sequential(nn.Linear(projected_dim,1024),nn.ReLU(),nn.Dropout(0.01))
        self.frame_half=nn.Sequential(nn.Linear(projected_dim,512),nn.ReLU(),nn.Dropout(0.01))
        self.frame_quarter=nn.Sequential(nn.Linear(projected_dim,256),nn.ReLU(),nn.Dropout(0.01))
        self.long_summary=nn.Sequential(nn.Linear(20*256,summary_width),nn.ReLU(),nn.Dropout(0.01))
        self.unified_controls=unified_controls
        # Encode all recorded and predicted control histories together.
        control_input_size=80+80+horizon*(3+vocab_size+2)+horizon*4
        self.control_history=nn.Sequential(nn.Linear(control_input_size,512),nn.ReLU(),nn.Dropout(0.01))
        self.delayed_memory=nn.ModuleList([
            nn.Sequential(nn.Linear(8192,1024),nn.ReLU()) for _ in range(3)
        ])
        if unified_controls:
            self.control_input=nn.Sequential(nn.Linear(512+vocab_size+2+1,512),nn.ReLU(),nn.Dropout(0.01))
            fusion_input=2048+1024+summary_width+512+8192+3*1024
        else:
            fusion_input=2048+1024+summary_width+512+vocab_size+2+1+8192+3*1024
        self.speed_input = speed_input
        self.speed_output = speed_output
        self.speed_head = nn.Sequential(nn.Linear(fusion_width, 128), nn.ReLU(), nn.Linear(128, 1), nn.Softplus()) if speed_output else None
        fusion_input += 2 if speed_input else 0
        self.fusion=nn.Sequential(nn.Linear(fusion_input,fusion_width),nn.ReLU(),nn.Dropout(0.01),nn.Linear(fusion_width,fusion_width),nn.ReLU(),nn.Dropout(0.01))
        self.state=nn.Linear(fusion_width,8192)
        self.future_head=nn.Sequential(nn.Linear(fusion_width,fusion_width),nn.ReLU(),nn.Linear(fusion_width,3*64*64))
        self.future_refine=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,3,3,padding=1))
        # One autoregressive hidden state for coordinated keyboard/mouse actions.
        self.action_initial=nn.Linear(fusion_width,action_width)
        self.action_cell=nn.GRUCell(3+vocab_size+2+4,action_width)
        self.keyboard=nn.Linear(action_width,3+vocab_size+2)
        self.mouse=nn.Linear(action_width,4)
        self.vocab_size=vocab_size; self.horizon=horizon
        self.state_clip=1.0
        self.future_enabled=False
        self.feature_cache = {}
        self.feature_cache_limit = 0
        self.historical_image_loader = None
        self.feature_cache_hits = 0
        self.feature_cache_misses = 0
    def encode_image(self, image):
        if self.pretrained:
            mean = image.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            std = image.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
            image = (image - mean) / std
        return self.visual_projection(self.encoder(image))

    def forward(self,previous,current,older2,older3,long_images,history,held,dimensions,state,older_states,frame_keys=None,control_available=None,mouse_history=None,previous_keyboard=None,previous_mouse=None,current_frame_keep=None,control_history_keep=None,profile_timing=None,historical_features=None,speed=None):
        def mark(name, start):
            if profile_timing is not None:
                if current.device.type == 'mps': torch.mps.synchronize()
                elif current.device.type == 'cuda': torch.cuda.synchronize()
                profile_timing[name] = profile_timing.get(name, 0.0) + time.perf_counter() - start
                return time.perf_counter()
            return start
        clock=time.perf_counter() if profile_timing is not None else 0.0
        state=state.clamp(-self.state_clip,self.state_clip)
        # Current frames train the shared encoder exactly once per step.
        # All historical encodings are detached and cached per session/path/size.
        current_feature=self.encode_image(current)
        # Expose only detached features for the persistent Play history.
        self.last_current_feature=current_feature.detach()
        if historical_features is not None:
            previous_feature,half2_feature,half3_feature,long_features=historical_features
        elif frame_keys is None:
            # Standalone benchmark compatibility.
            with torch.no_grad():
                previous_feature=self.encode_image(previous)
                half_features=self.encode_image(torch.cat((older2,older3),dim=0))
                long_features=self.encode_image(long_images.flatten(0,1))
            half2_feature,half3_feature=half_features.chunk(2,dim=0)
            long_features=long_features.reshape(current.size(0),20,-1)
        else:
            # Cache one full-resolution feature per physical frame. Historical
            # features are detached, never backpropagated through the encoder.
            all_keys=[frame_keys[0],frame_keys[2],frame_keys[3]]
            all_keys.extend([[sample[n] for sample in frame_keys[4]] for n in range(20)])
            outputs=[]
            for keys in all_keys:
                found=[None]*len(keys)
                missing=[]
                for n,key in enumerate(keys):
                    if key is None:
                        found[n]=torch.zeros_like(current_feature[:1]).detach()
                        continue
                    cache=self.feature_cache.setdefault(key[0],OrderedDict())
                    if key[1] in cache:
                        found[n]=cache[key[1]]
                        self.feature_cache_hits+=1
                    else:
                        missing.append((n,key))
                        self.feature_cache_misses+=1
                if missing:
                    if self.historical_image_loader is None:
                        raise RuntimeError("Historical feature cache miss without image loader")
                    with torch.no_grad():
                        images=self.historical_image_loader([key for _,key in missing],current.device)
                        encoded=self.encode_image(images)
                    for (n,key),feature in zip(missing,encoded.split(1,dim=0)):
                        found[n]=feature.detach()
                        self.feature_cache[key[0]][key[1]]=feature.detach()
                outputs.append(torch.cat(found,dim=0))
            previous_feature,half2_feature,half3_feature=outputs[:3]
            long_features=torch.stack(outputs[3:],dim=1)
            for n,key in enumerate(frame_keys[1]):
                self.feature_cache.setdefault(key[0],OrderedDict())[key[1]]=current_feature[n:n+1].detach()
        clock=mark('encoder_and_feature_cache',clock)
        a=self.frame(previous_feature)
        b=self.frame(current_feature)
        c=self.frame_half(half2_feature)
        d=self.frame_half(half3_feature)
        long_projected=self.frame_quarter(long_features)
        long_summary=self.long_summary(long_projected.flatten(1))
        if control_available is None:
            control_available=torch.ones(current.size(0),1,device=current.device)
        if mouse_history is None: mouse_history=history.new_zeros(history.size(0),80)
        if previous_keyboard is None: previous_keyboard=history.new_zeros(history.size(0),self.horizon*(3+self.vocab_size+2))
        if previous_mouse is None: previous_mouse=history.new_zeros(history.size(0),self.horizon*4)
        if control_history_keep is not None:
            history=history*control_history_keep
            mouse_history=mouse_history*control_history_keep
        controls=self.control_history(torch.cat((history,mouse_history,
            previous_keyboard.flatten(1),previous_mouse.flatten(1)),dim=-1))
        if current_frame_keep is not None:
            b=b*current_frame_keep
        if self.unified_controls:
            controller=self.control_input(torch.cat((controls,held,dimensions,control_available),dim=-1))
            fusion_parts=[a,b,c,d,long_summary,controller,state]
        else:
            fusion_parts=[a,b,c,d,long_summary,controls,held,dimensions,control_available,state]
        if self.speed_input:
            fusion_parts.append(state.new_zeros(state.size(0),2) if speed is None else speed)
        fused=self.fusion(torch.cat(fusion_parts+[
            layer(older.clamp(-self.state_clip,self.state_clip)) for layer,older in zip(self.delayed_memory,older_states)],dim=-1))
        self.predicted_speed = self.speed_head(fused).squeeze(-1) if self.speed_head is not None else None
        clock=mark('feature_fusion',clock)
        action_state=self.action_initial(fused)
        feedback=fused.new_zeros(fused.size(0),3+self.vocab_size+2+4)
        keyboard_steps=[]
        mouse_steps=[]
        for _ in range(self.horizon):
            action_state=self.action_cell(feedback,action_state)
            kp=self.keyboard(action_state)
            mp=self.mouse(action_state)
            keyboard_steps.append(kp)
            mouse_steps.append(mp)
            # Both predictions feed the SAME GRU at the next step.
            feedback=torch.cat((torch.tanh(kp),torch.tanh(mp)),dim=-1)
        clock=mark('autoregressive_actions',clock)
        future=self.future_refine(self.future_head(fused).reshape(-1,3,64,64)).sigmoid() if self.future_enabled else None
        mark('future_frame_head',clock)
        return torch.stack(keyboard_steps,dim=1),torch.stack(mouse_steps,dim=1),self.state(fused),future

def future_diversity_loss(predicted, weight=0.5, threshold=0.2, sample_pixels=128):
    """Estimate batch-wide pairwise MAE using random disjoint pairs and pixels."""
    batch_size, channels, height, width = predicted.shape
    if batch_size < 2 or weight == 0:
        zero = predicted.new_zeros(())
        return zero, zero
    device = predicted.device
    pairs = batch_size // 2
    order = torch.randperm(batch_size, device=device)
    pixels = torch.randint(height * width, (sample_pixels,), device=device)
    # Gather only sampled pixels before pairing; no full-image pair tensors.
    sampled = predicted.flatten(2).index_select(2, pixels)
    a = sampled.index_select(0, order[:pairs])
    b = sampled.index_select(0, order[pairs:2 * pairs])
    mae = (a - b).abs().mean()
    return weight * (1 - mae / threshold).clamp(min=0), mae.detach()


def loss_fn(k,m,batch,vocab_size,action_loss_scale=1.0,mouse_loss_scale=None):
    if mouse_loss_scale is None: mouse_loss_scale=action_loss_scale
    *_,kt,kid,kup,kd,kmask,mt,mmask=batch
    typ=k[:,:,:3]; identity=k[:,:,3:3+vocab_size]; delay=k[:,:,3+vocab_size]; down=k[:,:,4+vocab_size]
    # End-of-sequence is type 0; padded slots are supervised as END.
    ce=nn.functional.cross_entropy(typ.transpose(1,2),kt)
    denom=kmask.sum().clamp(min=1)
    ce=ce+(nn.functional.cross_entropy(identity.transpose(1,2),kid,reduction="none")*kmask).sum()/denom
    ce=ce+(nn.functional.binary_cross_entropy_with_logits(down,kup,reduction="none")*kmask).sum()/denom*.1
    ce=ce+(nn.functional.smooth_l1_loss(nn.functional.softplus(delay),kd,reduction="none")*kmask).sum()/denom
    mdelay=nn.functional.softplus(m[:,:,0]); movement=m[:,:,1:3]
    md=(nn.functional.smooth_l1_loss(mdelay,mt[:,:,0],reduction="none")*mmask).sum()/mmask.sum().clamp(min=1)
    md=md+(nn.functional.smooth_l1_loss(movement,mt[:,:,1:3],reduction="none").mean(-1)*mmask).sum()/mmask.sum().clamp(min=1)
    end=nn.functional.binary_cross_entropy_with_logits(m[:,:,3],mmask)
    return action_loss_scale*ce+mouse_loss_scale*md+end,(action_loss_scale*ce).detach(),(mouse_loss_scale*md).detach(),end.detach()

def mse_loss(k,m,batch,vocab_size,frame_weights=None,action_loss_scale=1.0,mouse_loss_scale=None):
    if mouse_loss_scale is None: mouse_loss_scale=action_loss_scale
    """Masked one-hot regression with optional per-frame importance weighting."""
    *_,kt,kid,kup,kd,kmask,mt,mmask=batch
    weights = (torch.ones(k.size(0),device=k.device,dtype=k.dtype)
               if frame_weights is None else frame_weights.to(device=k.device,dtype=k.dtype))
    weights = weights / weights.mean().clamp(min=1e-6)
    w = weights[:,None]
    type_target=nn.functional.one_hot(kt,3).to(k.dtype)
    identity_target=nn.functional.one_hot(kid,vocab_size).to(k.dtype)
    type_loss=(((k[:,:,:3].sigmoid()-type_target).square().mean(dim=(1,2)))*weights).mean()
    key_mask=kmask*w
    denom=key_mask.sum().clamp(min=1)
    identity_loss=((k[:,:,3:3+vocab_size].sigmoid()-identity_target).square().mean(-1)*key_mask).sum()/denom
    down_loss=((k[:,:,4+vocab_size].sigmoid()-kup).square()*key_mask).sum()/denom
    delay_loss=((torch.sigmoid(k[:,:,3+vocab_size])-kd/10).square()*key_mask).sum()/denom
    keyboard_loss=type_loss+identity_loss+down_loss+delay_loss
    mouse_mask=mmask*w
    mdenom=mouse_mask.sum().clamp(min=1)
    mouse_delay=((torch.sigmoid(m[:,:,0])-mt[:,:,0]/10).square()*mouse_mask).sum()/mdenom
    mouse_delta=((torch.tanh(m[:,:,1:3])-mt[:,:,1:3].clamp(-1,1)).square().mean(-1)*mouse_mask).sum()/mdenom
    mouse_loss=mouse_delay+mouse_delta
    end_loss=(((torch.sigmoid(m[:,:,3])-mmask).square().mean(dim=1))*weights).mean()
    return action_loss_scale*keyboard_loss+mouse_loss_scale*mouse_loss+end_loss,(action_loss_scale*keyboard_loss).detach(),(mouse_loss_scale*mouse_loss).detach(),end_loss.detach()

def mae_loss(k,m,batch,vocab_size,frame_weights=None,action_loss_scale=1.0,mouse_loss_scale=None):
    if mouse_loss_scale is None: mouse_loss_scale=action_loss_scale
    """Frequency-weighted masked one-hot mean absolute error."""
    *_,kt,kid,kup,kd,kmask,mt,mmask=batch
    weights = (torch.ones(k.size(0),device=k.device,dtype=k.dtype)
               if frame_weights is None else frame_weights.to(device=k.device,dtype=k.dtype))
    weights = weights / weights.mean().clamp(min=1e-6)
    w = weights[:,None]
    type_target=nn.functional.one_hot(kt,3).to(k.dtype)
    identity_target=nn.functional.one_hot(kid,vocab_size).to(k.dtype)
    type_loss=(((k[:,:,:3].sigmoid()-type_target).abs().mean(dim=(1,2)))*weights).mean()
    key_mask=kmask*w
    denom=key_mask.sum().clamp(min=1)
    identity_loss=((k[:,:,3:3+vocab_size].sigmoid()-identity_target).abs().mean(-1)*key_mask).sum()/denom
    down_loss=((k[:,:,4+vocab_size].sigmoid()-kup).abs()*key_mask).sum()/denom
    delay_loss=((torch.sigmoid(k[:,:,3+vocab_size])-kd/10).abs()*key_mask).sum()/denom
    keyboard_loss=type_loss+identity_loss+down_loss+delay_loss
    mouse_mask=mmask*w
    mdenom=mouse_mask.sum().clamp(min=1)
    mouse_delay=((torch.sigmoid(m[:,:,0])-mt[:,:,0]/10).abs()*mouse_mask).sum()/mdenom
    mouse_delta=((torch.tanh(m[:,:,1:3])-mt[:,:,1:3].clamp(-1,1)).abs().mean(-1)*mouse_mask).sum()/mdenom
    mouse_loss=mouse_delay+mouse_delta
    end_loss=(((torch.sigmoid(m[:,:,3])-mmask).abs().mean(dim=1))*weights).mean()
    return action_loss_scale*keyboard_loss+mouse_loss_scale*mouse_loss+end_loss,(action_loss_scale*keyboard_loss).detach(),(mouse_loss_scale*mouse_loss).detach(),end_loss.detach()

def emit(**values):
    print(json.dumps(values,allow_nan=False),flush=True)

def physical_memory_gib():
    """Installed physical memory, not currently free memory."""
    import os
    if sys.platform == "darwin":
        import subprocess
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"]).strip()) / 1024**3
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return status.ullTotalPhys / 1024**3
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True);p.add_argument("--output",required=True)
    p.add_argument("--keys", default=None, help="Comma-separated allowed keyboard keycodes; empty excludes all keyboard keys")
    p.add_argument("--epochsignal-url",default=os.environ.get("EPOCHSIGNAL_URL",""),help="EpochSignal server origin, e.g. https://example.com")
    p.add_argument("--epochsignal-project",default=os.environ.get("EPOCHSIGNAL_PROJECT","gameainet"))
    p.add_argument("--epochsignal-version",default=os.environ.get("EPOCHSIGNAL_VERSION",""))
    p.add_argument("--resume",action="store_true",help="Continue from output/latest.pt; --epochs specifies additional epochs")
    p.add_argument("--init-checkpoint",default="",help="Initialize a new run from a previous checkpoint")
    p.add_argument("--init-mode",choices=["random","imagenet","core","full"],default="",help="Core transfers shared weights and resets controls")
    p.add_argument("--epochs",type=int,default=20);p.add_argument("--batch",type=int,default=2)
    p.add_argument("--lr",type=float,default=0.0001)
    p.add_argument("--sequence",type=int,default=8)
    p.add_argument("--fusion-width",type=int,choices=[1024,2048,3072,4096],default=4096)
    p.add_argument("--action-width",type=int,choices=[256,512,768,1024],default=1024)
    p.add_argument("--summary-width",type=int,choices=[256,512,768,1024],default=1024)
    p.add_argument("--backbone",choices=["mobilenet","mobilenet_large","resnet18","resnet34","resnet50","resnet101","efficientnet","efficientnet_b2","efficientnet_b3","efficientnet_b4"],default="mobilenet")
    p.add_argument("--pretrained",action="store_true",help="Initialize image encoder with TorchVision ImageNet weights (downloads on first use)")
    p.add_argument("--mouse",choices=["auto","cursor","raw"],default="auto")
    p.add_argument("--loss",choices=["mse","mae","composite"],default="mse")
    p.add_argument("--action-loss-scale",type=float,default=100.0,help="Keyboard loss multiplier (default 100)")
    p.add_argument("--mouse-loss-scale",type=float,default=500.0,help="Mouse loss multiplier (default 500)")
    p.add_argument("--state-clip",type=float,default=1.0)
    p.add_argument("--future-frames",action="store_true")
    p.add_argument("--future-diversity-weight",type=float,default=0.5)
    p.add_argument("--future-diversity-threshold",type=float,default=0.2)
    p.add_argument("--future-diversity-pixels",type=int,default=128)
    p.add_argument("--current-frame-dropout",type=float,default=0.005,help="Training-only probability of masking the current frame features (default 0.5%%)")
    p.add_argument("--control-history-dropout",type=float,default=0.005,help="Training-only probability of jointly masking keyboard and mouse history (default 0.5%%)")
    p.add_argument("--horizontal-flip",type=float,default=0)
    p.add_argument("--flip-left",type=int)
    p.add_argument("--flip-right",type=int)
    p.add_argument("--color-augmentation",action="store_true",
                   help="Apply consistent brightness, contrast and saturation jitter to every frame in each training stream")
    p.add_argument("--brightness",type=float,default=0.2)
    p.add_argument("--contrast",type=float,default=0.2)
    p.add_argument("--saturation",type=float,default=0.2)
    p.add_argument("--sharpness",type=float,default=0.25,help="Maximum additional unsharp-mask strength (0-1)")
    p.add_argument("--hue",type=float,default=0.02,help="Maximum hue shift in fractions of a full turn (0-0.1)")
    p.add_argument("--training-cache-gib",type=float,default=16.0,
                   help="Maximum GiB for decoded training image tensors")
    p.add_argument("--validation-cache-gib",type=float,default=4.0,
                   help="Maximum RAM GiB for persistent validation image images; 0 disables")
    p.add_argument("--prefetch-steps",type=int,default=8)
    p.add_argument("--prefetch-workers",type=int,default=4,help="Parallel CPU batch preparation workers; 1 disables parallel preparation")
    p.add_argument("--profile-steps",type=int,default=8)
    p.add_argument("--no-disk-image-cache",action="store_true",help="Disable persistent lossless 224px resized-frame cache")
    p.add_argument("--video-fps",type=float,default=5.0)
    p.add_argument("--video-aspect-width",type=float,default=4.0)
    p.add_argument("--video-aspect-height",type=float,default=3.0)
    p.add_argument("--video-streams",type=int,default=2)
    p.add_argument("--tbptt-frames",type=int,default=2)
    args=p.parse_args()
    if args.resume and (args.init_checkpoint or args.init_mode):
        p.error('--resume cannot be combined with checkpoint initialization')
    init_mode=args.init_mode or ('full' if args.init_checkpoint else 'imagenet' if args.pretrained else 'random')
    if init_mode in ('core','full') and not args.init_checkpoint:
        p.error('--init-checkpoint is required for core/full')
    if init_mode in ('random','imagenet') and args.init_checkpoint:
        p.error('--init-checkpoint requires core or full mode')
    if args.video_fps<=0 or args.video_aspect_width<=0 or args.video_aspect_height<=0:
        p.error("Video FPS and aspect ratio dimensions must be positive")
    if args.video_streams < 0 or args.video_streams >= args.batch or args.tbptt_frames < 1:
        p.error("--video-streams must be between 0 and batch-1; --tbptt-frames must be positive")
    if not math.isfinite(args.training_cache_gib) or not math.isfinite(args.validation_cache_gib) or args.training_cache_gib<0 or args.training_cache_gib+args.validation_cache_gib>physical_memory_gib()*0.8//4*4:
        p.error("Combined training and validation image caches must not exceed 80% of installed RAM (rounded down to 4 GiB)")
    if not math.isfinite(args.validation_cache_gib) or args.validation_cache_gib<0:
        p.error("--validation-cache-gib must be a nonnegative finite number")
    if not math.isfinite(args.future_diversity_weight) or args.future_diversity_weight < 0:
        p.error("--future-diversity-weight must be nonnegative and finite")
    if not math.isfinite(args.future_diversity_threshold) or not 0 < args.future_diversity_threshold <= 1:
        p.error("--future-diversity-threshold must be in (0,1]")
    if args.future_diversity_pixels < 1:
        p.error("--future-diversity-pixels must be positive")
    if not math.isfinite(args.action_loss_scale) or args.action_loss_scale <= 0:
        p.error("--action-loss-scale must be positive and finite")
    if not math.isfinite(args.mouse_loss_scale) or args.mouse_loss_scale <= 0:
        p.error("--mouse-loss-scale must be positive and finite")
    for name,value in (("--current-frame-dropout",args.current_frame_dropout),("--control-history-dropout",args.control_history_dropout)):
        if not math.isfinite(value) or not 0 <= value < 1:
            p.error(f"{name} must be finite and in [0,1)")
    if args.prefetch_workers < 1 or args.prefetch_workers > 32:
        p.error("--prefetch-workers must be between 1 and 32")
    if args.prefetch_steps < 0 or args.profile_steps < 0:
        p.error("--prefetch-steps and --profile-steps must be nonnegative")
    if not math.isfinite(args.state_clip) or args.state_clip<=0:
        p.error("--state-clip must be a positive finite number")
    if any(not math.isfinite(value) or value<0 or value>1 for value in (args.brightness,args.contrast,args.saturation,args.sharpness)) or not math.isfinite(args.hue) or not 0<=args.hue<=0.1:
        p.error("Brightness, contrast, saturation and sharpness must be 0..1; hue must be 0..0.1")
    dataset_path=Path(args.dataset)
    # Import MP4 files once before training. Cached extracted frames are reused
    # in subsequent epochs and runs, with no decoding in the training hot path.
    video_files=sorted(p for p in dataset_path.iterdir() if p.is_file() and p.suffix.lower()==".mp4") if dataset_path.is_dir() else []
    if video_files:
        from import_video import import_video
        recorded=[p for p in dataset_path.iterdir() if p.is_dir() and (p/"frames.csv").exists() and (p/"events.csv").exists()]
        reference_aspect=None
        for session_dir in recorded:
            for candidate in (session_dir/"frames").glob("*"):
                if candidate.suffix.lower() in (".jpg",".jpeg",".png"):
                    with Image.open(candidate) as reference:
                        reference_aspect=reference.width/reference.height
                    break
            if reference_aspect is not None: break
        if reference_aspect is None:
            reference_aspect=args.video_aspect_width/args.video_aspect_height
        for video_path in video_files:
            output_dir=dataset_path/(video_path.stem+"_video")
            import_video(video_path,output_dir,args.video_fps,reference_aspect)
    validation_dirs = [dataset_path / name for name in ("val", "validation") if (dataset_path / name).is_dir()]
    explicit_validation = bool(validation_dirs)
    if explicit_validation:
        roots = sorted(p.parent for p in dataset_path.rglob("frames.csv"))
        validation_roots = {p.parent.resolve() for d in validation_dirs for p in d.rglob("frames.csv")}
        if not validation_roots:
            raise ValueError("val/ or validation/ exists but contains no sessions")
        if not any(root.resolve() not in validation_roots for root in roots):
            raise ValueError("No training sessions outside validation directory")
    else:
        roots = [x for x in dataset_path.iterdir() if x.is_dir() and (x/"frames.csv").exists()] if dataset_path.is_dir() else []
        if (dataset_path/"frames.csv").exists(): roots=[dataset_path]
        validation_roots = set()
    sessions=[(r,read_csv(r/"events.csv") if (r/"events.csv").exists() else [],read_csv(r/"frames.csv")) for r in roots]
    if not sessions: raise ValueError("No sessions with frames.csv found")
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    checkpoint=None
    if args.resume:
        checkpoint_path=out/"latest.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Cannot resume: {checkpoint_path} does not exist")
        checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    recommendation=mouse_diagnostic([e for _,events,_ in sessions for e in events])
    detected_mode=("raw" if recommendation.startswith("raw") else "cursor") if args.mouse=="auto" else args.mouse
    # Freeze output dimensions and mouse interpretation on resume. Unknown actions
    # map to UNK, preserving the existing model and AdamW optimizer shapes.
    vocab=checkpoint["vocab"] if checkpoint is not None else vocab_for(sessions)
    if args.keys is not None:
        if checkpoint is not None or init_mode == "full":
            p.error("Keyboard vocabulary cannot be changed when resuming or loading all weights")
        try:
            allowed_keys = {"k"+str(int(key.strip())) for key in args.keys.split(",") if key.strip()}
        except ValueError:
            p.error("--keys must contain integer keycodes")
        vocab = [key for key in vocab if not key.startswith("k") or key in allowed_keys]
        emit(kind="info", message="Selected keyboard vocabulary: "+", ".join(key for key in vocab if key.startswith("k")))
    mode=checkpoint["mouse_mode"] if checkpoint is not None and args.mouse=="auto" else detected_mode
    if checkpoint is not None:
        new_actions=sorted(set(vocab_for(sessions))-set(vocab))
        if new_actions:
            emit(kind="info",message=f"Ignoring {len(new_actions)} new action classes (mapped to UNK): "+", ".join(new_actions))
    ds=Sessions(sessions,vocab,mode)
    if len(ds)<2: raise ValueError("Need at least 3 usable frames")
    random.seed(42); torch.manual_seed(42)
    # Freeze original per-session validation boundaries in a durable manifest.
    # Older checkpoints predate the manifest: reconstruct their 90/10 split
    # from unchanged recordings, then persist it before continuing.
    manifest_path=out/"validation_split.json"
    if args.resume and manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest.get("version")!=1:
            raise ValueError("Unsupported validation split manifest version")
        if manifest.get("split_mode", "chronological") != ("explicit" if explicit_validation else "chronological"):
            raise ValueError("Validation mode changed; use a new training output directory.")
        original=manifest["sessions"]
    else:
        original={}
    partitions=[]
    partition_controlled=[]
    manifest_sessions=dict(original)
    added_sessions=0
    for group in ds.session_ranges:
        if len(group)<4:
            continue
        root=ds.items[group[0]][0]
        identity=str(root.resolve())
        if explicit_validation:
            is_validation = root.resolve() in validation_roots
            if identity in original:
                saved = original[identity]
                if (len(group) != saved["frames"] or
                    ds.items[group[0]][2]["file"] != saved["first_frame"] or
                    ds.items[group[-1]][2]["file"] != saved["last_frame"] or
                    saved.get("validation", False) != is_validation):
                    raise ValueError(f"Original recording changed: {identity}")
            else:
                manifest_sessions[identity] = {
                    "frames": len(group), "training_frames": 0 if is_validation else len(group),
                    "validation": is_validation,
                    "first_frame": ds.items[group[0]][2]["file"],
                    "last_frame": ds.items[group[-1]][2]["file"]}
                if args.resume: added_sessions += 1
            train_indices, val_indices = ([], group) if is_validation else (group, [])
        elif args.resume and identity not in original and manifest_path.exists():
            train_indices,val_indices=group,[]
            added_sessions+=1
        else:
            if identity in original:
                saved=original[identity]
                if len(group)!=saved["frames"] or ds.items[group[0]][2]["file"]!=saved["first_frame"] or ds.items[group[-1]][2]["file"]!=saved["last_frame"]:
                    raise ValueError(f"Original recording changed: {identity}. Validation split must remain fixed.")
                cut=saved["training_frames"]
            else:
                cut=max(2,min(len(group)-2,int(len(group)*.9)))
                manifest_sessions[identity]={
                    "frames":len(group),"training_frames":cut,
                    "first_frame":ds.items[group[0]][2]["file"],
                    "last_frame":ds.items[group[-1]][2]["file"]}
            train_indices,val_indices=group[:cut],group[cut:]
        partitions.append((train_indices,val_indices))
        partition_controlled.append(ds.has_controls[group[0]])
    if not partitions: raise ValueError("Need at least 5 usable frames per session")
    if explicit_validation and (not any(train for train,_ in partitions) or not any(val for _,val in partitions)):
        raise ValueError("Explicit validation needs usable sessions in both training and validation folders")
    if args.resume and manifest_path.exists():
        missing=set(original)-{str(ds.items[g[0]][0].resolve()) for g in ds.session_ranges if g}
        if missing: raise ValueError(f"Original recordings missing: {sorted(missing)}")
    if args.resume:
        emit(kind="info",message=f"Frozen validation: {len(manifest_sessions)} original recordings; {added_sessions} new recordings added to training only")
    ds.disk_cache_enabled = not args.no_disk_image_cache
    for cache_plan in ds.configure_session_caches(
            partitions,args.training_cache_gib,args.validation_cache_gib):
        emit(kind="info",message="Pinned dataset cache plan: "+json.dumps(cache_plan,sort_keys=True))
    # Prefer full recordings in every GPU batch, with video-only streams in
    # the remaining slots. A session is never mixed with another session's state.
    full=[i for i,controlled in enumerate(partition_controlled) if controlled]
    video=[i for i,controlled in enumerate(partition_controlled) if not controlled]
    full.sort(key=lambda i: sum(map(len, partitions[i])), reverse=True)
    video.sort(key=lambda i: sum(map(len, partitions[i])), reverse=True)
    order=[]
    while full or video:
        selected=full[:max(1,args.batch-args.video_streams)]+video[:args.video_streams]
        del full[:max(1,args.batch-args.video_streams)]
        del video[:args.video_streams]
        # If either dataset type is exhausted, use available sessions.
        remaining=args.batch-len(selected)
        if remaining:
            selected+=full[:remaining]
            del full[:remaining]
            remaining=args.batch-len(selected)
        if remaining:
            selected+=video[:remaining]
            del video[:remaining]
        order.extend(selected)
    partitions=[partitions[i] for i in order]
    partition_controlled=[partition_controlled[i] for i in order]
    if any(not x for x in partition_controlled) and not args.future_frames:
        raise ValueError("Video-only sessions require --future-frames to provide a supervised loss")
    # Two stable preview samples per session and phase.
    preview_indices={"train":set(),"val":set()}
    preview_metadata={}
    for session_number,(train_indices,val_indices) in enumerate(partitions,1):
        for phase,indices in (("train",train_indices),("val",val_indices)):
            eligible=[index for index in indices if all(path is not None and path.is_file() for path in ds.future_targets[index])]
            for fraction in (1/3,2/3):
                if not eligible: break
                chosen=eligible[min(len(eligible)-1,int(fraction*len(eligible)))]
                preview_indices[phase].add(chosen)
                preview_metadata[(phase,chosen)]=(session_number,1 if fraction<0.5 else 2)
    # Estimate action rarity exclusively on training frames to avoid validation leakage.
    # Preserve chronological recurrent streams; weight their losses, not their sampling order.
    from collections import Counter
    activity=Counter()
    frame_features={}
    for train_indices,_ in partitions:
        for index in train_indices:
            root,previous,current,keyboard,mouse,keyboard_times,mouse_times=ds.items[index]
            t=num(current,"t")
            prev_t=num(previous,"t")
            ki0=bisect_right(keyboard_times,prev_t)
            ki1=bisect_right(keyboard_times,t)
            mi0=bisect_right(mouse_times,prev_t)
            mi1=bisect_right(mouse_times,t)
            features=set()
            for event in keyboard[ki0:ki1]:
                prefix="key" if event["type"].startswith("key") else "button"
                code=int(num(event,"keycode" if prefix=="key" else "button"))
                features.add(prefix+":"+str(code)+":"+("down" if event["type"].endswith("down") else "up"))
            if mi1>mi0:
                features.add("mouse_move")
            frame_features[index]=features
            activity.update(features)
    training_frames=max(1,len(frame_features))
    frame_weights={}
    for index,features in frame_features.items():
        # Square-root inverse frequency, capped to prevent rare events dominating.
        bonuses=[min(9.0, math.sqrt(training_frames/max(1,activity[name]))) for name in features]
        frame_weights[index]=min(10.0,1.0+sum(bonuses)/math.sqrt(max(1,len(bonuses))))
    emit(kind="info",message="Action-aware training weights: idle=1.0, active=2.0–10.0; "+", ".join(
        f"{name}: {count}/{training_frames} frames" for name,count in activity.most_common()))
    if args.batch < len(partitions):
        emit(kind="info",message="Batch size is limited by the number of sessions; sessions are processed in groups.")
    device=torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    source=torch.load(args.init_checkpoint,map_location="cpu",weights_only=False) if args.init_checkpoint else None
    if source is not None and source.get("backbone")!=args.backbone:
        raise ValueError("Transfer requires the same visual backbone")
    if source is not None and init_mode=="full" and (source["vocab"]!=vocab or source.get("mouse_mode")!=mode):
        raise ValueError("Full transfer requires matching controls and mouse mode; use core mode otherwise")
    pretrained = checkpoint.get("pretrained", False) if checkpoint is not None else (source.get("pretrained",False) if source is not None else init_mode=="imagenet")
    widths=(checkpoint if checkpoint is not None else source or {}).get("architecture_widths",{})
    widths={key:widths.get(key,default) for key,default in (("fusion",4096),("action",1024),("summary",1024))} if (checkpoint is not None or source is not None) else {"fusion":args.fusion_width,"action":args.action_width,"summary":args.summary_width}
    if source is not None and widths != {"fusion":args.fusion_width,"action":args.action_width,"summary":args.summary_width}:
        raise ValueError("Checkpoint transfer requires matching network widths")
    model=Model(args.backbone,len(vocab),pretrained=pretrained,
                load_pretrained=init_mode=="imagenet" and checkpoint is None,
                visual_projection=checkpoint.get("visual_projection",False) if checkpoint is not None else (source.get("visual_projection",True) if source is not None else True),
                unified_controls=checkpoint.get("unified_controls",False) if checkpoint is not None else True,
                fusion_width=widths["fusion"],action_width=widths["action"],summary_width=widths["summary"],speed_input=(checkpoint if checkpoint is not None else source).get("speed_input",False) if checkpoint is not None or source is not None else True,speed_output=(checkpoint if checkpoint is not None else source).get("speed_output",False) if checkpoint is not None or source is not None else True).to(device)
    if source is not None:
        if not source.get("unified_controls",False):
            raise ValueError("Transfer requires a unified-controller checkpoint; legacy checkpoints can still resume")
        if init_mode=="full":
            model.load_state_dict(source["model"],strict=True)
        else:
            prefixes=("control_history.","control_input.","action_initial.","action_cell.","keyboard.","mouse.")
            shared={k:v for k,v in source["model"].items() if not k.startswith(prefixes)}
            result=model.load_state_dict(shared,strict=False)
            if result.unexpected_keys or any(not k.startswith(prefixes) for k in result.missing_keys):
                raise ValueError(f"Incompatible shared weights: {result}")
        emit(kind="info",message=f"Initialized {init_mode} from {args.init_checkpoint}; new vocabulary has {len(vocab)} keys")
    model.state_clip=args.state_clip
    model.future_enabled=args.future_frames
    if not args.future_frames:
        model.future_head.requires_grad_(False)
        model.future_refine.requires_grad_(False)
    # Fused AdamW is faster on tested PyTorch 2.8/MPS; preserve compatibility elsewhere.
    optimizer_variant="fused"
    try:
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,fused=True)
    except (TypeError,RuntimeError,ValueError,NotImplementedError) as exc:
        optimizer_variant="default"
        emit(kind="info",message=f"Fused AdamW unavailable ({exc}); using default AdamW")
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
    emit(kind="info",message=f"AdamW implementation: {optimizer_variant}; torch={torch.__version__}; device={device}")
    start_epoch=0
    best=float("inf")
    if args.resume:
        for key,expected in (("vocab",vocab),("backbone",args.backbone),
                             ("mouse_mode",mode),("future_frames",args.future_frames),
                             ("loss",args.loss)):
            if checkpoint.get(key)!=expected:
                raise ValueError(f"Cannot resume: checkpoint {key}={checkpoint.get(key)!r}, current={expected!r}")
        if args.pretrained != pretrained:
            emit(kind="info",message="Resume uses the checkpoint's original pretrained setting.")
        if checkpoint.get("action_decoder")!="joint_gru_v1" or checkpoint.get("control_history_encoder")!="joint_512_v1":
            raise ValueError("Cannot resume: checkpoint architecture differs from the joint decoder + joint control history encoder; start a fresh training run")
        model.load_state_dict(checkpoint["model"],strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        emit(kind="info",message=f"Restored AdamW optimizer state; implementation={optimizer_variant}")
        start_epoch=int(checkpoint["epoch"])
        if start_epoch<1:
            raise ValueError("Cannot resume: invalid checkpoint epoch")
        if (out/"metrics.csv").exists():
            with (out/"metrics.csv").open(newline="") as history:
                for record in csv.DictReader(history):
                    try:
                        best=min(best,float(record["val_loss"]))
                    except (ValueError,KeyError,TypeError):
                        pass
        emit(kind="info",message=f"Resuming after epoch {start_epoch}; training {args.epochs} additional epochs")
    if not manifest_path.exists() or not args.resume:
        manifest_path.write_text(json.dumps({"version":1,"split_mode":"explicit" if explicit_validation else "chronological","sessions":manifest_sessions},indent=2))
    (out/"config.json").write_text(json.dumps({
        "vocab":vocab,"mouse_mode":mode,"mouse_recommendation":recommendation,
        "architecture_widths":widths,"backbone":args.backbone,"gradient_accumulation_frames":args.sequence,"memory_gradient_across_frames":args.tbptt_frames>1,"tbptt_frames":args.tbptt_frames,"video_streams":args.video_streams,"controlled_sessions":sum(partition_controlled),"video_only_sessions":len(partition_controlled)-sum(partition_controlled),"loss":args.loss,"action_loss_scale":args.action_loss_scale,"mouse_loss_scale":args.mouse_loss_scale,"action_decoder":"joint_gru_v1","control_history_encoder":"joint_512_v1","unified_controls":model.unified_controls,"init_mode":init_mode,"init_checkpoint":args.init_checkpoint,"state_clip":args.state_clip,"future_frames":args.future_frames,
        "validation_fraction":0.1,"session_count":len(partitions),
        "visual_context_resolutions":[224,224,112,112,56,56],"recurrent_state_size":8192,"delayed_memory_frames":[10,20,40],"delayed_memory_features":1024,
        "validation_inherits_training_state":True,"parallel_session_batching":True,
        "prefetch_steps":args.prefetch_steps,"prefetch_workers":args.prefetch_workers,"profile_steps":args.profile_steps,
        "validation_cache_gib":args.validation_cache_gib,
        "training_cache_gib":args.training_cache_gib,
        "current_frame_dropout":args.current_frame_dropout,"control_history_dropout":args.control_history_dropout,
        "color_augmentation":args.color_augmentation,
        "brightness":args.brightness,"contrast":args.contrast,"saturation":args.saturation,
        "sharpness":args.sharpness,"hue":args.hue
    },indent=2))
    emit(kind="info",message=f"{len(ds)} frames, {len(partitions)} sessions, {len(vocab)} classes, {device}; mouse={mode} ({recommendation}); keyboard loss scale={args.action_loss_scale:g}; mouse loss scale={args.mouse_loss_scale:g}")
    metrics_path=out/"metrics.csv"
    if not args.resume:
        with metrics_path.open("w",newline="") as f:
            csv.writer(f).writerow(["epoch","train_loss","val_loss","keyboard_loss","mouse_loss","end_loss","future_loss","train_unweighted_mse","val_unweighted_mse","train_keyboard_loss","train_mouse_loss"])

    active_epoch=0
    skipped=0
    def prepare_step(indices):
        rows,targets,usable,errors=[],[],[],[]
        for slot,index in indices:
            try:
                cpu_row=ds[index]
                if not all(torch.isfinite(x).all().item() for x in cpu_row if x.is_floating_point()):
                    raise ValueError("non-finite input tensor")
                rows.append(cpu_row)
                targets.append(ds.future_grid(index) if args.future_frames else None)
                usable.append((slot,index))
            except (OSError,ValueError,FloatingPointError) as error:
                errors.append((slot,index,str(error)))
        return rows,targets,usable,errors

    def synchronize():
        if device.type=="mps": torch.mps.synchronize()
        elif device.type=="cuda": torch.cuda.synchronize()

    def apply_color_jitter(images, factors):
        """One transform per stream, shared across every temporal image and resolution.

        factors: [batch, 5] = brightness, contrast, saturation, sharpening,
        hue rotation in radians. Sharpness is never reduced.
        """
        original_shape=images.shape
        images=images.reshape(-1,3,*images.shape[-2:])
        repeats=images.size(0)//factors.size(0)
        factors=factors.repeat_interleave(repeats,dim=0)
        brightness,contrast,saturation,sharpness,hue=[
            factors[:,j].view(-1,1,1,1) for j in range(5)]
        gray=(images[:,0:1]*0.2989+images[:,1:2]*0.587+
              images[:,2:3]*0.114)
        result=gray+(images-gray)*saturation
        mean=gray.mean(dim=(-3,-2,-1),keepdim=True)
        result=(mean+(result-mean)*contrast)*brightness
        # Rotate chrominance in YIQ space; keep luminance fixed.
        y=0.299*result[:,0:1]+0.587*result[:,1:2]+0.114*result[:,2:3]
        i=0.596*result[:,0:1]-0.274*result[:,1:2]-0.322*result[:,2:3]
        q=0.211*result[:,0:1]-0.523*result[:,1:2]+0.312*result[:,2:3]
        ci=torch.cos(hue);si=torch.sin(hue)
        ir=i*ci-q*si
        qr=i*si+q*ci
        result=torch.cat((y+0.956*ir+0.621*qr,
                          y-0.272*ir-0.647*qr,
                          y-1.106*ir+1.703*qr),dim=1).clamp(0,1)
        # 3x3 replicate-padded blur for unsharp masking. Applied after
        # resizing so each resolution gets a matching spatial operation.
        if torch.any(sharpness>0):
            blurred=nn.functional.avg_pool2d(
                nn.functional.pad(result,(1,1,1,1),mode="replicate"),3,stride=1)
            result=result+sharpness*(result-blurred)
        return result.clamp(0,1).reshape(original_shape)

    if not 0 <= args.horizontal_flip <= 1:
        raise ValueError("Invalid horizontal flip probability")
    flip_pair = None
    if args.horizontal_flip:
        left,right = "k"+str(args.flip_left),"k"+str(args.flip_right)
        if left == right or left not in vocab or right not in vocab:
            raise ValueError("Horizontal flip requires two distinct selected directional keys")
        flip_pair = (vocab.index(left),vocab.index(right))
    flipped_streams=set()
    def mirror_row(row):
        row=list(row)
        a,b=flip_pair
        row[1]=row[1].flip(-1)
        history=row[5].clone().reshape(-1,4)
        ids=(history[:,0]*len(vocab)).round().long()
        valid=history[:,3]>0
        history[valid & (ids==a),0]=b/len(vocab)
        history[valid & (ids==b),0]=a/len(vocab)
        row[5]=history.flatten()
        held=row[6].clone()
        held[a],held[b]=held[b].clone(),held[a].clone()
        row[6]=held
        row[7]=row[7].clone()
        row[7][0]=1-row[7][0]
        ids=row[9]
        row[9]=torch.where(ids==a,b,torch.where(ids==b,a,ids))
        row[13]=row[13].clone()
        row[13][...,1].neg_()
        mouse=row[15].clone().reshape(-1,4)
        mouse[:,0].neg_()
        row[15]=mouse.flatten()
        return tuple(row)

    augmentation_for_phase={}
    def load_historical_features(keys, target_device):
        # Cold-start context may precede the first current frame of a session.
        # Decode and augment such frames once, then retain their feature vector.
        images=[]
        for stream_id,path in keys:
            image=ds.image_tensor(Path(path),ds.image_size)
            if stream_id in augmentation_for_phase:
                image=apply_color_jitter(image.unsqueeze(0),
                    augmentation_for_phase[stream_id].unsqueeze(0)).squeeze(0)
            if stream_id in flipped_streams:
                image=image.flip(-1)
            images.append(image)
        return torch.stack(images).to(target_device)

    model.historical_image_loader=load_historical_features

    tracemalloc.start(8)
    def memory_probe(label, collect=False, release_mps=False):
        if device.type=="mps": torch.mps.synchronize()
        before=memory_diagnostics(model)
        collected=gc.collect() if collect else None
        if release_mps and device.type=="mps": torch.mps.empty_cache()
        if device.type=="mps": torch.mps.synchronize()
        after=memory_diagnostics(model)
        fields=("macos_phys_footprint_gib","process_rss_gib","mps_tensor_gib",
                "mps_driver_gib","python_traced_current_gib","encoder_feature_cache_gib")
        delta={key:round(after[key]-before[key],4) for key in fields
               if isinstance(before.get(key),(int,float)) and isinstance(after.get(key),(int,float))}
        emit(kind="info",message="Memory boundary "+label+": "+json.dumps(
            {"before":before,"after":after,"delta":delta,
             "gc_collected":collected,"mps_cache_released":release_mps},sort_keys=True))
    memory_peak_footprint=[0]
    memory_last_log=[0.0]
    def memory_checkpoint(label, force=False):
        now=time.monotonic()
        if not force and now-memory_last_log[0]<60:
            return
        memory_last_log[0]=now
        footprint=macos_memory_footprint()
        if footprint is not None:
            memory_peak_footprint[0]=max(memory_peak_footprint[0],footprint)
        stats=memory_diagnostics(model)
        stats["sampled_peak_phys_footprint_gib"]=round(memory_peak_footprint[0]/1024**3,3)
        stats["training_image_cache_gib"]=round(ds.training_cache_bytes/1024**3,3)
        stats["validation_image_cache_gib"]=round(ds.validation_cache_bytes/1024**3,3)
        stats["feature_cache_entries"]=sum(len(cache) for cache in model.feature_cache.values())
        stats["note"]="Memory categories overlap; do not sum RSS, footprint and MPS driver"
        emit(kind="info",message="Memory checkpoint "+label+": "+json.dumps(stats,sort_keys=True))

    key_distribution = {}
    common_epoch_metrics = {}
    distribution_keys = [int(v[1:]) for v in vocab if v.startswith("k")]
    distribution_indices = {key:i for i,key in enumerate(distribution_keys)}
    def run_phase(phase, initial_states=None):
        nonlocal skipped
        phase_wall_start=time.perf_counter()
        memory_checkpoint(phase+" start",force=True)
        training=phase=="train"
        model.train(training)
        totals=torch.zeros(9,dtype=torch.float64)
        speed_metrics=torch.zeros(4,device=device)
        total_frames=0
        phase_total=sum(len(part[0 if training else 1]) for part in partitions)
        last_report=0
        final_states={}
        previews=[]
        stage_names=("prefetch_wait","prefetch_prepare","cpu_stack","device_transfer","augmentation","recurrent_assembly",
                     "encoder_and_feature_cache","feature_fusion","autoregressive_actions",
                     "future_frame_head","loss_and_diagnostics","forward_and_loss","backward","gradient_scaling","gradient_clipping","gradient_finite_check","optimizer_step","optimizer")
        profile_samples={name:[] for name in stage_names}
        profile_batches=0
        profiled_optimizer_updates=0
        def add_sample(name, duration):
            profile_samples[name].append(duration*1000)
        def summary(values):
            values=sorted(values)
            if not values: return None
            return {"count":len(values),"mean_ms":round(statistics.mean(values),2),
                    "median_ms":round(statistics.median(values),2),
                    "p95_ms":round(values[min(len(values)-1,math.ceil(.95*len(values))-1)],2),
                    "max_ms":round(values[-1],2)}
        # Spread synchronized samples throughout each phase instead of profiling
        # only the initial warm-up batches.
        profiled_steps=set()
        consecutive_nonfinite_updates=0
        # Each stream keeps its own state for the entire session partition.
        # Recurrent gradients cross frames within each truncated window.
        streams=[part[0 if training else 1] for part in partitions]
        next_indices = {a:b for stream in streams for a,b in zip(stream,stream[1:]) if ds.items[a][0]==ds.items[b][0] and ds.items[a][2] is ds.items[b][1]}
        recorded_counts = [0]*len(distribution_keys)
        predicted_counts = [0]*len(distribution_keys)
        distribution_frames = 0
        common_predictions, common_targets, common_probabilities, common_times, common_sessions = [], [], [], [], []
        mouse_error_sum = 0.0
        mouse_error_count = 0
        # Draw once per session stream per epoch, not once per frame. Thus
        # cached historical CNN features and the current frame see identical
        # augmentation even when a frame is revisited later.
        augmentation={}
        if training and args.color_augmentation:
            for stream_id in range(len(streams)):
                augmentation[stream_id]=torch.tensor([
                    random.uniform(1-args.brightness,1+args.brightness),
                    random.uniform(1-args.contrast,1+args.contrast),
                    random.uniform(1-args.saturation,1+args.saturation),
                    random.uniform(0,args.sharpness),
                    random.uniform(-args.hue,args.hue)*2*math.pi
                ],device="cpu",dtype=torch.float32)
        flipped_streams.clear()
        if training and flip_pair is not None:
            flipped_streams.update(i for i in range(len(streams)) if random.random()<args.horizontal_flip)
        augmentation_for_phase.clear()
        augmentation_for_phase.update(augmentation)
        max_streams=max(1,min(args.batch,len(streams)))
        emit(kind="info",message=f"{phase}: parallel recurrent streams={max_streams} (batch size={args.batch}, sessions={len(streams)})")
        for offset in range(0,len(streams),max_streams):
            group=streams[offset:offset+max_streams]
            positions=[0]*len(group)
            states=[(initial_states[offset+slot][0].detach().clone() if initial_states is not None and offset+slot in initial_states else torch.zeros(1,8192,device=device)) for slot in range(len(group))]
            memories=[([x.detach().clone() for x in initial_states[offset+slot][1]] if initial_states is not None and offset+slot in initial_states else []) for slot in range(len(group))]
            previous_predictions=[(initial_states[offset+slot][2].detach().clone(),initial_states[offset+slot][3].detach().clone())
                if initial_states is not None and offset+slot in initial_states and len(initial_states[offset+slot])>=4
                else (torch.zeros(1,model.horizon,3+len(vocab)+2,device=device),
                      torch.zeros(1,model.horizon,4,device=device)) for slot in range(len(group))]
            schedule=[[(slot,indices[step]) for slot,indices in enumerate(group) if step<len(indices)]
                      for step in range(max(len(indices) for indices in group))]
            sample_indices={min(len(schedule)-1, int((i+.5)*len(schedule)/args.profile_steps)) for i in range(args.profile_steps)} if args.profile_steps else set()
            def timed_prepare(batch_schedule):
                start=time.perf_counter()
                rows,targets,usable,errors=prepare_step(batch_schedule)
                # Perform augmentation inside the existing bounded CPU prefetch
                # workers. Replace the prepared image tensors rather than holding
                # an additional augmented batch alongside the original.
                if augmentation:
                    for j,(slot,index) in enumerate(usable):
                        factor=augmentation[offset+slot].unsqueeze(0)
                        row=list(rows[j])
                        for image_index in (1,):
                            image=row[image_index]
                            row[image_index]=apply_color_jitter(image.unsqueeze(0),factor).squeeze(0)
                        rows[j]=tuple(row)
                        if args.future_frames and targets[j] is not None:
                            targets[j]=apply_color_jitter(targets[j].unsqueeze(0),factor).squeeze(0)
                for j,(slot,index) in enumerate(usable):
                    if offset+slot in flipped_streams:
                        rows[j]=mirror_row(rows[j])
                        if targets[j] is not None:
                            # Four chronological 32px tiles: mirror each tile, not their order.
                            t=targets[j]
                            targets[j]=torch.cat([part.flip(-1) for part in t.split(32,dim=-1)],dim=-1)
                return (rows,targets,usable,errors),time.perf_counter()-start
            with ThreadPoolExecutor(max_workers=args.prefetch_workers,thread_name_prefix="gameainet-prefetch") as executor:
                futures={}
                def submit_ahead(cursor):
                    for step in range(cursor,min(len(schedule),cursor+args.prefetch_steps)):
                        if step not in futures:
                            futures[step]=executor.submit(timed_prepare,schedule[step])
                cursor=0
                submit_ahead(cursor)
                while cursor<len(schedule):
                    # Advance all active sessions together. Each GPU forward sees a
                    # batch of independent streams, never consecutive frames of one stream.
                    optimizer.zero_grad(set_to_none=True) if training else None
                    accumulated=0
                    chunk_parts=[]
                    window_losses=[]
                    diagnostic_samples=[]
                    for step in range(max(1,args.tbptt_frames if training else args.sequence)):
                        if cursor>=len(schedule): break
                        step_index=cursor
                        profiling=step_index in sample_indices
                        tick=time.perf_counter()
                        if args.prefetch_steps:
                            (rows,targets,usable,errors),prepare_duration=futures.pop(cursor).result()
                        else:
                            (rows,targets,usable,errors),prepare_duration=timed_prepare(schedule[cursor])
                        cursor+=1
                        submit_ahead(cursor)
                        for slot,index in schedule[cursor-1]: positions[slot]+=1
                        for slot,index,error in errors:
                            skipped+=1
                            emit(kind="info",message=f"Skipping {phase} session {offset+slot+1}, frame {index}: {error}")
                        if profiling:
                            add_sample('prefetch_wait',time.perf_counter()-tick)
                            add_sample('prefetch_prepare',prepare_duration)
                            synchronize()
                            tick=time.perf_counter()
                        if not usable: continue
                        stacked=[torch.stack([row[j] for row in rows]) for j in range(len(rows[0]))]
                        if profiling:
                            add_sample("cpu_stack",time.perf_counter()-tick)
                            tick=time.perf_counter()
                        batch=[tensor.to(device) for tensor in stacked]
                        if profiling:
                            synchronize()
                            add_sample("device_transfer",time.perf_counter()-tick)
                            tick=time.perf_counter()
                        if profiling:
                            synchronize()
                            add_sample("augmentation",time.perf_counter()-tick)
                            tick=time.perf_counter()
                        current=torch.cat([states[slot] for slot,_ in usable],dim=0)
                        delayed=[torch.cat([memories[slot][-lag] if len(memories[slot])>=lag else torch.zeros_like(states[slot])
                                           for slot,_ in usable],dim=0) for lag in (10,20,40)]
                        if profiling:
                            synchronize()
                            add_sample("recurrent_assembly",time.perf_counter()-tick)
                            tick=time.perf_counter()
                        with torch.set_grad_enabled(training):
                            # Batch across sessions; the shared encoder now runs on
                            # 2*N images per resolution instead of one session at a time.
                            # Pass per-image identities so the shared encoder can
                            # reuse detached historical features across batched steps.
                            keys=[[] for _ in range(5)]
                            for slot,index in usable:
                                root,previous_frame,current_frame,*_=ds.items[index]
                                half2,half3,long_paths=ds.context_frames[index]
                                paths=(root / previous_frame["file"],root / current_frame["file"],half2,half3)
                                for j,path in enumerate(paths):
                                    keys[j].append((offset+slot,str(path)))
                                keys[4].append([(offset+slot,str(path)) if path is not None else None for path in long_paths])
                            availability=torch.tensor([[float(ds.has_controls[index])] for _,index in usable],device=device)
                            prior_k=torch.cat([previous_predictions[slot][0] for slot,_ in usable],dim=0)
                            prior_m=torch.cat([previous_predictions[slot][1] for slot,_ in usable],dim=0)
                            # Mask projected current-frame features AFTER the encoder/cache, so
                            # missing observations never poison cached historical features.
                            current_keep=(torch.rand(len(usable),1,device=device)>=args.current_frame_dropout).to(batch[0].dtype) if training and args.current_frame_dropout else None
                            control_keep=(torch.rand(len(usable),1,device=device)>=args.control_history_dropout).to(batch[0].dtype) if training and args.control_history_dropout else None
                            model_profile={} if profiling else None
                            speed_target = batch[16]
                            if model.speed_output and training:
                                speed_keep = (torch.rand_like(speed_target[:, :1]) >= 0.5).to(speed_target.dtype)
                            elif model.speed_output:
                                # Stable validation assignment independent of epoch and batch ordering.
                                import hashlib
                                speed_keep = speed_target.new_tensor([[hashlib.sha256(str(ds.items[index][0] / ds.items[index][2]["file"]).encode()).digest()[0] % 2] for _,index in usable])
                            else:
                                speed_keep = torch.ones_like(speed_target[:, :1])
                            k,m,next_states,future_preds=model(*batch[:8],current,delayed,frame_keys=keys,
                                control_available=availability,mouse_history=batch[15],
                                previous_keyboard=prior_k,previous_mouse=prior_m,
                                current_frame_keep=current_keep,control_history_keep=control_keep,
                                profile_timing=model_profile,speed=speed_target * speed_keep)
                            if profiling:
                                synchronize()
                                loss_start=time.perf_counter()
                            controlled_indices=[j for j,(_,index) in enumerate(usable) if ds.has_controls[index]]
                            if controlled_indices:
                                controlled_batch=[part[controlled_indices] for part in batch[:15]]
                                if args.loss in ("mse","mae"):
                                    importance=torch.tensor([frame_weights.get(usable[j][1],1.0) if training else 1.0 for j in controlled_indices],device=device)
                                    loss,kl,ml,el=(mae_loss if args.loss=="mae" else mse_loss)(k[controlled_indices],m[controlled_indices],controlled_batch,len(vocab),importance,action_loss_scale=args.action_loss_scale,mouse_loss_scale=args.mouse_loss_scale)
                                else:
                                    loss,kl,ml,el=loss_fn(k[controlled_indices],m[controlled_indices],controlled_batch,len(vocab),action_loss_scale=args.action_loss_scale,mouse_loss_scale=args.mouse_loss_scale)
                            else:
                                loss=torch.zeros((),device=device)
                                kl=ml=el=loss.detach()
                            if model.predicted_speed is not None:
                                valid_speed = speed_target[:,1]
                                speed_error = nn.functional.smooth_l1_loss(model.predicted_speed, speed_target[:,0], reduction="none", beta=0.05)
                                loss = loss + (speed_error * valid_speed).sum() / valid_speed.sum().clamp(min=1)
                                with torch.no_grad():
                                    absolute = (model.predicted_speed-speed_target[:,0]).abs()*200
                                    retained = valid_speed*speed_keep[:,0]
                                    masked = valid_speed*(1-speed_keep[:,0])
                                    speed_metrics += torch.stack([(absolute*retained).sum(),retained.sum(),(absolute*masked).sum(),masked.sum()])
                            # Comparable diagnostic: unweighted MSE on identical predictions/targets.
                            with torch.no_grad():
                                raw_mse=(mse_loss(k[controlled_indices].detach(),m[controlled_indices].detach(),controlled_batch,len(vocab))[0]
                                         if controlled_indices else torch.zeros((),device=device))
                            future_loss=torch.zeros((),device=device)
                            diversity_loss=diversity_mae=diversity_count=future_loss
                            if args.future_frames and future_preds is not None:
                                valid=[j for j,t in enumerate(targets) if t is not None]
                                if valid:
                                    expected=torch.stack([targets[j] for j in valid]).to(device)
                                    future_loss=(nn.functional.l1_loss if args.loss=="mae" else nn.functional.mse_loss)(future_preds[valid],expected)
                                    loss=loss+future_loss
                                    if args.future_diversity_weight > 0 and len(valid) >= 2:
                                        diversity_loss,diversity_mae=future_diversity_loss(
                                            future_preds[valid],args.future_diversity_weight,
                                            args.future_diversity_threshold,args.future_diversity_pixels)
                                        diversity_count=future_loss.new_ones(())
                                        if training:
                                            loss=loss+diversity_loss
                        if profiling:
                            synchronize()
                            add_sample("forward_and_loss",time.perf_counter()-tick)
                            add_sample("loss_and_diagnostics",time.perf_counter()-loss_start)
                            for name,duration in model_profile.items(): add_sample(name,duration)
                        # Compare continuous cumulative normalized mouse displacement over 50 ms.
                        with torch.no_grad():
                            mouse_rows = m.detach()
                            mouse_delay = nn.functional.softplus(mouse_rows[:,:,0]) if args.loss=="composite" else mouse_rows[:,:,0].sigmoid()*10
                            mouse_delta = mouse_rows[:,:,1:3] if args.loss=="composite" else mouse_rows[:,:,1:3].tanh()
                            active = (mouse_rows[:,:,3].sigmoid() >= .5).to(mouse_delta.dtype).cumprod(dim=1)
                            predicted_delta = (mouse_delta * (active * (mouse_delay.cumsum(dim=1)<=.05)).unsqueeze(-1)).sum(dim=1)
                            target_mouse, target_mask = batch[13], batch[14]
                            actual_delta = (target_mouse[:,:,1:3] * (target_mask * (target_mouse[:,:,0].cumsum(dim=1)<=.05)).unsqueeze(-1)).sum(dim=1)
                            mouse_indices = [j for j,(_,index) in enumerate(usable) if ds.has_controls[index] and ds.items[index][4]]
                            if mouse_indices:
                                mouse_error_sum += float((predicted_delta[mouse_indices]-actual_delta[mouse_indices]).abs().sum())
                                mouse_error_count += 2*len(mouse_indices)
                        # Replay predicted key transitions up to the next recorded screenshot.
                        # Match the playback decoder's action ordering and confidence threshold.
                        if distribution_keys:
                            with torch.no_grad():
                                key_rows = k.detach().cpu()
                                scores = (torch.softmax(key_rows[:,:,:3],dim=-1) if args.loss=="composite" else torch.sigmoid(key_rows[:,:,:3]))
                                types = scores.argmax(-1)
                                confidence = scores.max(-1).values
                                identities = key_rows[:,:,3:3+len(vocab)].argmax(-1)
                                delays = torch.sigmoid(key_rows[:,:,3+len(vocab)])*10
                                down_probabilities = torch.sigmoid(key_rows[:,:,4+len(vocab)])
                                downs = down_probabilities>=.5
                                identity_probabilities = (key_rows[:,:,3:3+len(vocab)].softmax(-1) if args.loss=="composite" else key_rows[:,:,3:3+len(vocab)].sigmoid())
                                for j,(slot,index) in enumerate(usable):
                                    nxt = next_indices.get(index)
                                    if nxt is None or not ds.has_controls[index] or not ds.has_controls[nxt]:
                                        continue
                                    current_frame = ds.items[index][2]
                                    next_frame = ds.items[nxt][2]
                                    def held_codes(frame):
                                        return {int(code) for code in (frame.get("held_keys") or "").replace("|",";").split(";") if code.strip()}
                                    actual = held_codes(next_frame)
                                    predicted = held_codes(current_frame)
                                    if offset+slot in flipped_streams:
                                        mapping={args.flip_left:args.flip_right,args.flip_right:args.flip_left}
                                        actual={mapping.get(code,code) for code in actual}
                                        predicted={mapping.get(code,code) for code in predicted}
                                    initial = predicted.copy()
                                    interval = num(next_frame,"t")-num(current_frame,"t")
                                    # Marginal probability of held state after up to four keyboard transitions.
                                    probability = np.array([float(code in initial) for code in distribution_keys])
                                    elapsed_soft = 0.
                                    soft_count = 0
                                    for row in range(types.shape[1]):
                                        if int(types[j,row]) == 0: break
                                        elapsed_soft += float(delays[j,row]) if row else 0.
                                        if elapsed_soft > .05: break
                                        if int(types[j,row]) != 1: continue
                                        q = float(scores[j,row,1])
                                        d = float(down_probabilities[j,row])
                                        for vi, identity in enumerate(vocab):
                                            if identity.startswith("k"):
                                                ki = distribution_indices[int(identity[1:])]
                                                weight = q * float(identity_probabilities[j,row,vi])
                                                probability[ki] = probability[ki]*(1-weight)+d*weight
                                        if d >= .5:
                                            soft_count += 1
                                            if soft_count == 4: break
                                    common_probabilities.append(probability)
                                    common_targets.append([code in actual for code in distribution_keys])
                                    common_times.append(num(next_frame,"t"))
                                    common_sessions.append(str(ds.items[index][0]))
                                    elapsed = 0.
                                    accepted = 0
                                    keyboard_presses = 0
                                    for row in range(types.shape[1]):
                                        typ = int(types[j,row])
                                        if typ==0: break
                                        if float(confidence[j,row])<.7: continue
                                        identity = vocab[int(identities[j,row])]
                                        if (typ==1 and not identity.startswith("k")) or (typ==2 and not identity.startswith("b")): continue
                                        elapsed = 0. if accepted==0 else elapsed+float(delays[j,row])
                                        accepted += 1
                                        if elapsed>.05: break
                                        if typ==1:
                                            code=int(identity[1:])
                                            if bool(downs[j,row]): predicted.add(code)
                                            else: predicted.discard(code)
                                            if bool(downs[j,row]):
                                                keyboard_presses += 1
                                                if keyboard_presses >= 4: break
                                    common_predictions.append([code in predicted for code in distribution_keys])
                                    for code in actual:
                                        if code in distribution_indices: recorded_counts[distribution_indices[code]]+=1
                                    for code in predicted:
                                        if code in distribution_indices: predicted_counts[distribution_indices[code]]+=1
                                    distribution_frames+=1
                        for j,(slot,index) in enumerate(usable):
                            states[slot]=next_states[j:j+1] if training and args.tbptt_frames>1 else next_states[j:j+1].detach()
                            previous_predictions[slot]=(k[j:j+1].detach(),m[j:j+1].detach())
                            memories[slot].append(states[slot])
                            if len(memories[slot])>40: memories[slot].pop(0)
                            if args.future_frames and targets[j] is not None and index in preview_indices[phase]:
                                previews.append((index,batch[1][j:j+1].detach().cpu(),future_preds[j:j+1].detach().cpu(),targets[j].unsqueeze(0).detach().cpu()))
                        if training:
                            diagnostic_samples.extend((str(ds.items[index][0]), str(ds.items[index][2].get("file")), index) for _,index in usable)
                            # Avoid retaining extra MPS tensors for routine diagnostics.
                            # Accumulate the complete temporal graph and backpropagate
                            # once at the end of the truncated sequence.
                            window_losses.append(loss * len(usable))
                        accumulated+=len(usable)
                        if profiling: profile_batches+=1
                        chunk_parts.append(torch.stack([loss.detach(),kl,ml,el,future_loss.detach(),raw_mse.detach(),diversity_loss.detach(),diversity_mae,diversity_count])*len(usable))
                    if not accumulated: continue
                    if training and not any(value.requires_grad for value in window_losses):
                        states=[state.detach() for state in states]
                        memories=[[value.detach() for value in history] for history in memories]
                        continue
                    optimizer_profile=bool(training and any(step in sample_indices for step in range(max(0,cursor-max(1,args.tbptt_frames)),cursor)))
                    if optimizer_profile:
                        synchronize()
                        optimizer_start=time.perf_counter()
                    if training:
                        backward_start=time.perf_counter() if optimizer_profile else None
                        torch.stack(window_losses).sum().backward()
                        if backward_start is not None:
                            synchronize()
                            add_sample("backward",time.perf_counter()-backward_start)
                            optimizer_start=time.perf_counter()
                        # Accumulated gradients are sums of per-step batch means.
                        gradients=[p.grad for p in model.parameters() if p.grad is not None]
                        # Batched MPS gradient scaling; retain an individual fallback.
                        if gradients:
                            try:
                                torch._foreach_mul_(gradients,1.0/accumulated)
                            except (RuntimeError,NotImplementedError):
                                for grad in gradients:
                                    grad.div_(accumulated)
                        if optimizer_profile:
                            synchronize()
                            add_sample("gradient_scaling",time.perf_counter()-optimizer_start)
                            clipping_start=time.perf_counter()
                        norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=False)
                        if optimizer_profile:
                            synchronize()
                            add_sample("gradient_clipping",time.perf_counter()-clipping_start)
                            finite_start=time.perf_counter()
                        # Only one host scalar read is needed for the safety decision.
                        gradients_finite=bool(torch.isfinite(norm).item())
                        if optimizer_profile:
                            add_sample("gradient_finite_check",time.perf_counter()-finite_start)
                            step_start=time.perf_counter()
                        if gradients_finite:
                            consecutive_nonfinite_updates=0
                            optimizer.step()
                        else:
                            skipped+=accumulated
                            consecutive_nonfinite_updates+=1
                            # Inspect individual gradients only on failure; avoid a
                            # full CPU synchronization for every successful update.
                            invalid=[]
                            for name,parameter in model.named_parameters():
                                if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                                    invalid.append(name)
                                    if len(invalid)>=8: break
                            diagnostic=", ".join(invalid) if invalid else "no individually non-finite gradient (norm overflow)"
                            samples=diagnostic_samples[:6]
                            finite_status=[
                                f"{name}={bool(torch.isfinite(tensor).all().item())}"
                                for name,tensor in (("loss",loss.detach()),("keyboard_output",k.detach()),
                                                    ("mouse_output",m.detach()),("recurrent_state",next_states.detach()))
                            ]
                            emit(kind="info",message=(
                                f"Gradient failure context: epoch={active_epoch}, batch_frames={accumulated}, "
                                f"samples={samples}, tensors=[{', '.join(finite_status)}], "
                                f"lr={optimizer.param_groups[0]['lr']}, tbptt={args.tbptt_frames}"))

                            emit(kind="info",message=f"Skipping {phase} update at epoch {active_epoch}: non-finite gradient norm ({float(norm.detach().cpu())}); affected: {diagnostic}; consecutive={consecutive_nonfinite_updates}")
                            optimizer.zero_grad(set_to_none=True)
                            if consecutive_nonfinite_updates>=5:
                                raise FloatingPointError(
                                    f"Aborting epoch {active_epoch} after 5 consecutive non-finite gradient updates. "
                                    f"First affected parameters: {diagnostic}. Last completed checkpoint remains unchanged.")
                            # Do not carry invalid recurrent activations or predictions
                            # into subsequent steps after an unstable update.
                            states=[torch.zeros_like(state) for state in states]
                            memories=[[] for _ in memories]
                            previous_predictions=[
                                (torch.zeros_like(keyboard),torch.zeros_like(mouse))
                                for keyboard,mouse in previous_predictions]
                            continue
                    if optimizer_profile:
                        synchronize()
                        add_sample("optimizer_step",time.perf_counter()-step_start)
                        add_sample("optimizer",time.perf_counter()-optimizer_start)
                        profiled_optimizer_updates+=1
                    # The next window must not reference the previous graph.
                    states=[state.detach() for state in states]
                    memories=[[value.detach() for value in history] for history in memories]
                    totals+=torch.stack(chunk_parts).sum(dim=0).detach().cpu().to(dtype=torch.float64)
                    total_frames+=accumulated
                    memory_checkpoint(phase+" progress")
                    if total_frames-last_report>=max(1,phase_total//100) or total_frames==phase_total:
                        emit(kind="progress",epoch=active_epoch,epochs=start_epoch+args.epochs,phase=phase,frames=total_frames,total=phase_total,percent=round(100*total_frames/max(1,phase_total),1))
                        last_report=total_frames
            for slot,state in enumerate(states):
                final_states[offset+slot]=(state.detach().clone(),[x.detach().clone() for x in memories[slot]],
                    previous_predictions[slot][0].detach().clone(),previous_predictions[slot][1].detach().clone())
        memory_checkpoint(phase+" end",force=True)
        elapsed=time.perf_counter()-phase_wall_start
        emit(kind="info",message=f"{phase} epoch {active_epoch}: {total_frames} frames in {elapsed:.2f}s ({total_frames/max(elapsed,1e-9):.2f} frames/s), profiler sampled {profile_batches} batched steps")
        if profile_batches:
            measured={key:summary(values) for key,values in profile_samples.items() if values}
            emit(kind="info",message=f"{phase} profiler distributed samples (synchronized; diagnostic only, milliseconds): {measured}")
            emit(kind="profile",epoch=active_epoch,phase=phase,sampled_batches=profile_batches,stages=measured)
        # Diversity metrics exclude steps with fewer than two valid predictions.
        totals[6:8] /= totals[8].clamp(min=1)
        totals[:6] /= max(1,total_frames)
        split = "train" if training else "validation"
        if distribution_frames:
            key_distribution[split+"_recorded"] = [100*v/distribution_frames for v in recorded_counts]
            key_distribution[split+"_predicted"] = [100*v/distribution_frames for v in predicted_counts]
        if model.speed_output:
            a,n,b,m = speed_metrics.tolist()
            emit(kind="speed_metrics",epoch=active_epoch,phase=phase,retained_mae_kmh=a/n if n else None,masked_mae_kmh=b/m if m else None,retained_count=int(n),masked_count=int(m))
            with (out/"speed_metrics.csv").open("a",newline="") as file:
                writer=csv.writer(file)
                if file.tell()==0: writer.writerow(["epoch","phase","retained_mae_kmh","masked_mae_kmh","retained_count","masked_count"])
                writer.writerow([active_epoch,phase,a/n if n else "",b/m if m else "",int(n),int(m)])
            emit(kind="info",message=f"{phase} speed MAE: OCR retained={a/n if n else float('nan'):.2f} km/h (n={int(n)}), OCR masked={b/m if m else float('nan'):.2f} km/h (n={int(m)})")
        if common_targets:
            from common_metrics import keyboard_mae, temporal_keyboard_accuracy, record_metrics
            metrics = dict(keyboard_mae=keyboard_mae(common_probabilities, common_targets),
                temporal_keyboard_accuracy=temporal_keyboard_accuracy(common_predictions, common_targets, common_times, common_sessions),
                mouse_mae=mouse_error_sum/mouse_error_count if mouse_error_count else None)
            common_epoch_metrics.update({split+"_"+key:value for key,value in metrics.items() if value is not None})
            record_metrics(out, active_epoch, split, lambda kind, **values: emit(kind=kind, **values), **metrics)
        return totals[:8].tolist(),final_states,previews

    def benchmark_inference():
        # Model-only, batch=1, no image decoding or input capture.
        # Synchronize MPS before and after each timed pass.
        sample=next((group[0] for group in ds.session_ranges if group),None)
        if sample is None: return None
        row=[x.unsqueeze(0).to(device) for x in ds[sample]]
        memory=torch.zeros(1,8192,device=device)
        older_memory=[torch.zeros_like(memory) for _ in range(3)]
        was_training=model.training
        model.eval()
        def sync():
            if device.type=="mps": torch.mps.synchronize()
            elif device.type=="cuda": torch.cuda.synchronize()
        durations=[]
        try:
            with torch.inference_mode():
                for iteration in range(15):
                    sync()
                    start=time.perf_counter()
                    _,_,next_memory,_=model(*row[:8],memory,older_memory,speed=row[16])
                    sync()
                    if iteration>=3: durations.append((time.perf_counter()-start)*1000)
                    memory=next_memory.detach()
        finally:
            model.train(was_training)
        return {"median_ms":float(torch.quantile(torch.tensor(durations),0.5)),
                "p95_ms":float(torch.quantile(torch.tensor(durations),0.95)),
                "min_ms":float(min(durations))}

    monitor = None
    if args.epochsignal_url:
        token = os.environ.get("EPOCHSIGNAL_TOKEN", "")
        if not token:
            emit(kind="info",message="EpochSignal disabled: set EPOCHSIGNAL_TOKEN in the training environment")
        else:
            import re
            import unicodedata
            def safe_slug(value):
                ascii_name = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii").lower()
                return re.sub(r"^-+|-+$", "", re.sub(r"[^a-z0-9]+", "-", ascii_name))
            version = args.epochsignal_version or safe_slug(out.name) or "training"
            project = args.epochsignal_project
            if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", value) for value in (project, version)):
                emit(kind="info",message="EpochSignal disabled: project/version must be URL-safe slugs")
            elif not args.epochsignal_url.startswith("https://"):
                emit(kind="info",message="EpochSignal disabled: HTTPS URL required")
            else:
                monitor = EpochSignalUploader(args.epochsignal_url, project, version, token, start_epoch + args.epochs)
                # Register the run before the first epoch completes. Heartbeats alone
                # update liveness but cannot populate target epochs or run status.
                # Do not reset history here: resumed runs must preserve prior epochs.
                monitor.update(start_epoch, {}, status="running")
                emit(kind="info",message=f"EpochSignal enabled: {project}/{version}")

    for epoch in range(start_epoch+1,start_epoch+args.epochs+1):
        epoch_wall_start=time.perf_counter()
        disk_before=(ds.disk_cache_hits,ds.disk_cache_misses,ds.disk_cache_errors,ds.disk_cache_decode_seconds,ds.disk_cache_build_seconds)
        active_epoch=epoch
        memory_probe(f"epoch {epoch} before train cache clear")
        ds.clear_image_cache()
        model.feature_cache.clear()
        memory_probe(f"epoch {epoch} after train cache clear",collect=True,release_mps=True)
        train_result,training_states,train_preview=run_phase("train")
        # Prototype mode: validation inherits the final training memory for each session.
        # This deliberately leaks context across the split; do not treat it as an
        # independent estimate of generalization.
        with torch.no_grad():
            memory_probe(f"epoch {epoch} before validation cache clear")
            ds.clear_image_cache()
            model.feature_cache.clear()
            memory_probe(f"epoch {epoch} after validation cache clear",collect=True,release_mps=True)
            val_result,_,preview=run_phase("val",{i:state for i,state in training_states.items() if i not in flipped_streams})
        # Never publish an invalid epoch or overwrite the last good checkpoint.
        if key_distribution:
            emit(kind="distribution",keys=distribution_keys,series=key_distribution)
        metric_names=("total_loss","keyboard_loss","mouse_loss","end_loss","future_loss","unweighted_mse","diversity_loss","diversity_mae")
        invalid_metrics=[
            f"{phase}.{name}={value!r}"
            for phase,values in (("train",train_result),("val",val_result))
            for name,value in zip(metric_names,values)
            if not math.isfinite(value)
        ]
        if invalid_metrics:
            emit(kind="info",message=f"Epoch {epoch} invalid metrics: "+", ".join(invalid_metrics))
            raise FloatingPointError(
                f"Epoch {epoch} produced non-finite metrics; checkpoint and metrics.csv not updated. "
                + ", ".join(invalid_metrics))
        memory_probe(f"epoch {epoch} before previews")
        preview_dir=out/"previews"
        for split,samples in (("train",train_preview),("val",preview)):
          for index,input_image,predicted_grid,target_grid in samples:
            preview_dir.mkdir(exist_ok=True)
            session_number,sample_number=preview_metadata[(split,index)]
            difference=(predicted_grid-target_grid).abs().mul(2).clamp(0,1)
            paths={}
            for name,tensor,size in (("input",input_image,224),("predicted",predicted_grid,448),("difference",difference,448)):
                pixels=tensor.squeeze(0).mul(255).clamp(0,255).byte().permute(1,2,0).contiguous()
                target=preview_dir/f"epoch_{epoch:04d}_{split}_session_{session_number:03d}_sample_{sample_number}_{name}.png"
                Image.frombytes("RGB",(pixels.shape[1],pixels.shape[0]),bytes(pixels.flatten().tolist())).resize((size,size),Image.Resampling.LANCZOS).save(target)
                paths[name]=str(target.resolve())
            emit(kind="preview",epoch=epoch,split=split,session=session_number,sample=sample_number,**paths)
        memory_probe(f"epoch {epoch} after previews",collect=True)
        disk_after=(ds.disk_cache_hits,ds.disk_cache_misses,ds.disk_cache_errors,ds.disk_cache_decode_seconds,ds.disk_cache_build_seconds)
        disk_delta=[after-before for after,before in zip(disk_after,disk_before)]
        emit(kind="info",message=f"Epoch {epoch} wall time (train + val + previews): {time.perf_counter()-epoch_wall_start:.1f}s; disk image cache hits={disk_delta[0]}, misses={disk_delta[1]}, errors={disk_delta[2]}, lookup/decode={disk_delta[3]:.2f}s, original decode/resize/write={disk_delta[4]:.2f}s")
        emit(kind="info",message=f"Frame cache (25 per session): {ds.image_cache_hits} hits, {ds.image_cache_misses} misses")
        emit(kind="info",message=f"Training RAM cache: {len(ds.training_cache)} images, {ds.training_cache_bytes/1024**3:.2f} GiB / {args.training_cache_gib:.2f} GiB cap")
        emit(kind="info",message=f"Persistent validation RAM cache: {len(ds.validation_cache)} images, {ds.validation_cache_bytes/1024**3:.2f} GiB / {args.validation_cache_gib:.2f} GiB cap")
        emit(kind="info",message=f"Encoder feature cache: {model.feature_cache_hits} hits, {model.feature_cache_misses} misses")
        memory_checkpoint("epoch "+str(epoch)+" summary",force=True)
        emit(kind="info",message="Epoch memory GC audit: "+json.dumps(
            epoch_memory_audit(model,"epoch "+str(epoch)),sort_keys=True))
        # Optimizer state contains AdamW's momentum/variance tensors.
        optimizer_bytes=sum(t.numel()*t.element_size()
            for state in optimizer.state.values() for t in state.values()
            if isinstance(t,torch.Tensor))
        emit(kind="info",message="Optimizer state memory: "+json.dumps({
            "adamw_state_gib":round(optimizer_bytes/1024**3,3),
            "adamw_parameter_groups":len(optimizer.param_groups)},sort_keys=True))
        memory_probe(f"epoch {epoch} before inference benchmark")
        latency=benchmark_inference()
        memory_probe(f"epoch {epoch} after inference benchmark",collect=True,release_mps=True)
        if latency is not None:
            emit(kind="inference_benchmark",epoch=epoch,**latency)
            with (out/"inference_latency.csv").open("a",newline="") as f:
                writer=csv.writer(f)
                if f.tell()==0: writer.writerow(["epoch","median_ms","p95_ms","min_ms"])
                writer.writerow([epoch,latency["median_ms"],latency["p95_ms"],latency["min_ms"]])
        if args.future_frames and args.future_diversity_weight > 0:
            emit(kind="info",message=f"Future diversity: train MAE={train_result[7]:.5f}, penalty={train_result[6]:.5f}; validation MAE={val_result[7]:.5f}, penalty={val_result[6]:.5f}")
        emit(kind="epoch",epoch=epoch,epochs=start_epoch+args.epochs,
             train_loss=train_result[0],val_loss=val_result[0],
             keyboard_loss=val_result[1],mouse_loss=val_result[2],
             train_keyboard_loss=train_result[1],train_mouse_loss=train_result[2],
             end_loss=val_result[3],future_loss=val_result[4],
             train_unweighted_mse=train_result[5],val_unweighted_mse=val_result[5],
             train_future_diversity_loss=train_result[6],val_future_diversity_loss=val_result[6],
             train_future_diversity_mae=train_result[7],val_future_diversity_mae=val_result[7])
        with metrics_path.open("a",newline="") as f:
            csv.writer(f).writerow([epoch,train_result[0],*val_result[:5],train_result[5],val_result[5],train_result[1],train_result[2]])
        if monitor is not None:
            # Visualizations are best-effort: a Pillow failure must not stop training.
            remote_preview = remote_plot = None
            try:
                remote_preview = epochsignal_comparison(preview_dir, epoch)
                remote_plot = epochsignal_loss_plot(metrics_path, preview_dir, epoch)
            except Exception as exc:
                emit(kind="info", message=f"EpochSignal visualization failed: {exc}")
            monitor.update(epoch, {
                "train_loss": train_result[0],
                "val_loss": val_result[0],
                "train_keyboard_loss": train_result[1],
                "train_mouse_loss": train_result[2],
                "keyboard_loss": val_result[1],
                "mouse_loss": val_result[2],
                "train_mse": train_result[5],
                "val_mse": val_result[5],
                "future_loss": val_result[4],
                **common_epoch_metrics,
            }, epoch_seconds=time.perf_counter()-epoch_wall_start,
                preview=remote_preview, plots=remote_plot,
                reset=(epoch == 1 and start_epoch == 0))
        memory_probe(f"epoch {epoch} before checkpoint save")
        checkpoint={"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                    "speed_input":model.speed_input,"speed_output":model.speed_output,"epoch":epoch,"vocab":vocab,"backbone":args.backbone,"pretrained":pretrained,
                     "visual_projection":not isinstance(model.visual_projection,nn.Identity),"architecture_widths":widths,
                    "mouse_mode":mode,"action_decoder":"joint_gru_v1","control_history_encoder":"joint_512_v1","unified_controls":model.unified_controls,"action_loss_scale":args.action_loss_scale,"mouse_loss_scale":args.mouse_loss_scale,"gradient_accumulation_frames":args.sequence,"memory_gradient_across_frames":False,"future_frames":args.future_frames,"loss":args.loss,"state_clip":args.state_clip,"recurrent_state_size":8192,"visual_context_resolutions":[224,224,112,112,56,56]}
        torch.save(checkpoint,out/"latest.pt")
        if val_result[0]<best:
            best=val_result[0]
            torch.save(checkpoint,out/"best.pt")
        memory_probe(f"epoch {epoch} after checkpoint save",collect=True,release_mps=True)
    if monitor is not None:
        monitor.update(start_epoch + args.epochs, {}, status="finished")
        monitor.close()
    emit(kind="done",message=f"Training complete; skipped frames/updates: {skipped}")

if __name__=="__main__":
    try: main()
    except Exception as e:
        import traceback
        emit(kind="error",message=str(e),traceback=traceback.format_exc())
        sys.exit(1)
