"""Generate complete Cityscapes pseudo-labels and fine-tune YOLO26s-sem."""
import argparse, csv, gc, json, random, sys, subprocess, time, os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from pathlib import Path
import numpy as np
from PIL import Image
from mlp_pipeline import sessions_under, choose_device, announce
from detector_benchmark import CITY_NAMES

TEACHERS = ("facebook/mask2former-swin-large-mapillary-vistas-semantic",)
ALIASES = {"lane marking - general":"road","lane marking - crosswalk":"road",
           "crosswalk - plain":"road","curb cut":"sidewalk","curb":"sidewalk",
           "bike lane":"road","service lane":"road","parking":"road",
           "bicyclist":"rider","motorcyclist":"rider","other rider":"rider",
           "traffic sign (front)":"traffic sign","traffic sign (back)":"traffic sign",
           "traffic sign front":"traffic sign","traffic sign back":"traffic sign",
           "utility pole":"pole","traffic sign frame":"pole","guard rail":"fence",
           "other vehicle":"car","on rails":"train","ego vehicle":"car"}
def normalize(name):
    return str(name).lower().strip().replace("_"," ")
def mapping(config):
    lut = np.full(max(map(int,config.id2label))+1,255,np.uint8)
    for k,name in config.id2label.items():
        name=normalize(name)
        name=ALIASES.get(name,name)
        if name in CITY_NAMES: lut[int(k)]=CITY_NAMES.index(name)
    if 0 not in lut or 13 not in lut:
        raise RuntimeError(f"Teacher has incompatible labels: {config.id2label}")
    return lut

def load_teacher(name,device):
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation, SegformerForSemanticSegmentation
    processor=AutoImageProcessor.from_pretrained(name)
    cls=SegformerForSemanticSegmentation if "segformer" in name else Mask2FormerForUniversalSegmentation
    model=cls.from_pretrained(name).eval().to(device)
    return [processor,model,mapping(model.config),device]

def predict_batch(teacher,images):
    import torch
    if not images: return []
    processor,model,lut,actual_device=teacher[:4]
    limit=teacher[4] if len(teacher)>4 else 2
    if len(images)>limit:
        return [mask for i in range(0,len(images),limit)
                for mask in predict_batch(teacher,images[i:i+limit])]
    inputs=processor(images=images,size={"height":512,"width":512},return_tensors="pt")
    if tuple(inputs["pixel_values"].shape[-2:]) != (512,512):
        raise RuntimeError(f"Unexpected teacher input shape: {inputs['pixel_values'].shape}")
    def run(target):
        with torch.inference_mode():
            result=model(**{k:v.to(target) for k,v in inputs.items()})
            masks=processor.post_process_semantic_segmentation(
                result,target_sizes=[(im.height,im.width) for im in images])
            if len(masks)!=len(images): raise RuntimeError("Incomplete teacher batch")
            return [lut[mask.cpu().numpy()] for mask in masks]
    try:
        return run(actual_device)
    except (RuntimeError, NotImplementedError) as exc:
        error=str(exc)
        if actual_device not in ("mps","cuda"): raise
    gc.collect()
    if actual_device=="mps": torch.mps.empty_cache()
    else: torch.cuda.empty_cache()
    if len(images)>1:
        limit=max(1,len(images)//2)
        teacher[4:]=[limit]
        announce("info",message=f"Teacher {model.config._name_or_path}: reducing batch to {limit}: {error}")
        return predict_batch(teacher,images)
    if actual_device!="mps": raise RuntimeError(error)
    announce("info",message=f"Teacher {model.config._name_or_path} falling back to CPU: {error}")
    model.to("cpu")
    teacher[3]="cpu"
    torch.mps.empty_cache()
    return run("cpu")

def save_teacher_preview(root,index,mask,accepted,original):
    folder=root/"previews"/f"{index:06d}"
    folder.mkdir(parents=True,exist_ok=True)
    palette=np.array([(128,64,128),(244,35,232),(70,70,70),(102,102,156),
        (190,153,153),(153,153,153),(250,170,30),(220,220,0),(107,142,35),
        (152,251,152),(70,130,180),(220,20,60),(255,0,0),(0,0,142),
        (0,0,70),(0,60,100),(0,80,100),(0,0,230),(119,11,32)],dtype=np.uint8)
    lut=np.zeros((256,3),dtype=np.uint8);lut[:19]=palette
    background=original.convert("RGB").resize((mask.shape[1],mask.shape[0]),Image.Resampling.BILINEAR)
    background.save(folder/"original.png")
    overlay=Image.blend(background,Image.fromarray(lut[mask]),0.5)
    overlay.save(folder/"mapillary.png")
    print(json.dumps({"teacher_preview":str(folder),"accepted":bool(accepted),
        "unmapped_fraction":float(np.mean(mask==255))}),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True);p.add_argument("--output",required=True)
    p.add_argument("--count",type=int,default=1000);p.add_argument("--epochs",type=int,default=50)
    from epochsignal import add_monitor_arguments, open_monitor
    add_monitor_arguments(p)
    args=p.parse_args()
    if not 500<=args.count<=10000: p.error("count must be 500–10000")
    try:
        import transformers
    except ImportError:
        announce("info",message="Installing teacher model dependencies")
        subprocess.check_call([sys.executable,"-m","pip","install","transformers>=4.48,<5","safetensors"])
    import torch
    from ultralytics import YOLO
    import yaml
    root=Path(args.output).resolve()/time.strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True,exist_ok=False)
    data=root/"dataset"
    rng=random.Random(42)
    sessions=[]
    for session in sessions_under(Path(args.dataset)):
        with (session/"frames.csv").open(newline="",encoding="utf-8-sig") as f:
            paths=list(dict.fromkeys(session/r["file"] for r in csv.DictReader(f) if r.get("file") and (session/r["file"]).is_file()))
        if paths:
            rng.shuffle(paths);sessions.append(paths)
    if len(sessions)<2: raise RuntimeError("At least two recording sessions are required for session-separated validation.")
    rng.shuffle(sessions)
    val_count=max(1,round(len(sessions)*.2))
    pools={"val":sessions[:val_count],"train":sessions[val_count:]}
    device=choose_device()
    teacher_device=device
    teachers=[]
    for name in TEACHERS:
        announce("info",message="Loading "+name)
        try:
            teachers.append(load_teacher(name,teacher_device))
        except (RuntimeError, NotImplementedError) as exc:
            if teacher_device != "mps": raise
            announce("info",message=f"Teacher loading on CPU after MPS error: {exc}")
            teachers.append(load_teacher(name,"cpu"))
    accepted=0
    checked=0
    started=time.perf_counter()
    with (root/"annotations.jsonl").open("w") as log:
        for split,target in (("val",args.count//5),("train",args.count-args.count//5)):
            for kind in ("images","masks"): (data/kind/split).mkdir(parents=True)
            count=0;attempt=0
            groups=pools[split]
            cursor=0
            while groups and count<target:
                paths=[]
                while groups and len(paths)<2:
                    cursor %= len(groups)
                    group=groups[cursor]
                    if not group:
                        groups.pop(cursor)
                        continue
                    paths.append(group.pop())
                    cursor+=1
                if not paths: break
                images=[]
                for path in paths:
                    with Image.open(path) as source: images.append(source.convert("RGB"))
                masks=predict_batch(teachers[0],images)
                for i,mask in enumerate(masks):
                    valid=bool(np.any(mask<19))
                    save_teacher_preview(root,checked+i,mask,valid,images[i])
                    if valid and count<target:
                        stem=f"{count:06d}"
                        images[i].resize((256,256),Image.Resampling.BILINEAR).save(data/"images"/split/(stem+".png"))
                        Image.fromarray(mask).resize((256,256),Image.Resampling.NEAREST).save(data/"masks"/split/(stem+".png"))
                        log.write(json.dumps({"split":split,"stem":stem,"source":str(paths[i]),"teacher":TEACHERS[0],"unmapped_fraction":float(np.mean(mask==255))})+"\n");log.flush()
                        count+=1;accepted+=1
                attempt+=len(paths);checked+=len(paths)
                elapsed=time.perf_counter()-started
                eta=f"{(args.count-accepted)*elapsed/accepted/60:.1f} min ETA" if accepted else "ETA pending"
                announce("info",message=f"{split}: {count}/{target} accepted; total {accepted}/{args.count}; {checked} checked; {elapsed/checked:.2f} s/frame; {eta}")
            if count<target:
                raise RuntimeError(f"Only {count}/{target} accepted in {split}; saved partial dataset, no training started.")
    del teachers
    gc.collect()
    if device=="cuda": torch.cuda.empty_cache()
    elif device=="mps": torch.mps.empty_cache()
    config=data/"dataset.yaml"
    config.write_text(yaml.safe_dump({"path":str(data),"train":"images/train","val":"images/val","masks_dir":"masks","names":dict(enumerate(CITY_NAMES))}))
    announce("info",message="Fine-tuning YOLO26s-sem at 256 × 256")
    model=YOLO("yolo26s-sem.pt",task="semantic")
    import math
    from epochsignal_visuals import loss_plot
    args.epochsignal_version = (args.epochsignal_version or "detector") + "-semantic-" + root.name
    monitor = open_monitor(args, announce)
    history = []
    last_epoch = 0
    last_metrics = {}
    epoch_started = time.perf_counter()
    training_started = epoch_started
    def report(trainer):
        nonlocal last_epoch, last_metrics, epoch_started
        try:
            epoch = int(trainer.epoch)+1
            raw = dict(trainer.label_loss_items(trainer.tloss, prefix="train"))
            raw.update(trainer.metrics or {})
            metrics = {}
            for key, value in raw.items():
                try:
                    value = float(value)
                    if math.isfinite(value): metrics[str(key)] = value
                except (ValueError, TypeError): pass
            for prefix, name in (("train/", "train_loss"), ("val/", "val_loss")):
                losses = [v for k,v in metrics.items() if k.startswith(prefix) and "loss" in k.lower()]
                if losses: metrics[name] = sum(losses)
            last_epoch, last_metrics = epoch, metrics
            history.append(dict(epoch=epoch, **metrics))
            keys = ["epoch"] + sorted({k for row in history for k in row if k != "epoch"})
            with (root/"metrics.csv").open("w",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=keys)
                writer.writeheader(); writer.writerows(history)
            now = time.perf_counter()
            seconds = now-epoch_started
            elapsed = now-training_started
            epoch_started = now
            plots = loss_plot(root/"metrics.csv",root,epoch)
            # Ultralytics validation plots are copied to immutable epoch paths.
            import shutil
            preview = None
            candidates = sorted(Path(trainer.save_dir).glob("val_batch*pred*"))
            if candidates:
                target = root/f"epoch_{epoch:04d}_preview{candidates[0].suffix}"
                shutil.copyfile(candidates[0],target)
                preview = str(target)
            announce("fine_epoch",epoch=epoch,total=args.epochs,metrics=metrics,
                     elapsed=elapsed,eta=elapsed/epoch*max(0,args.epochs-epoch),
                     plots=plots or "",preview=preview or "")
            if monitor:
                monitor.update(epoch,metrics,epoch_seconds=seconds,preview=preview,plots=plots,reset=epoch==1)
        except Exception as exc:
            announce("info",message=f"Fine-tuning monitoring error: {exc}")
    model.add_callback("on_fit_epoch_end",report)
    announce("fine_start",total=args.epochs)
    status = "failed"
    try:
        model.train(data=str(config),imgsz=256,epochs=args.epochs,batch=16,device=device,
                workers=0,lr0=.0005,optimizer="AdamW",project=str(root),name="student",exist_ok=True,plots=True)
        status = "finished"
    except KeyboardInterrupt:
        status = "stopped"
        raise
    finally:
        if monitor:
            monitor.update(last_epoch,last_metrics,status=status)
            monitor.close()
    best=Path(model.trainer.best)
    if not best.is_file(): raise RuntimeError("Training did not produce best.pt")
    announce("info",message=f"Fine-tuned weights: {best}")
if __name__=="__main__": main()
