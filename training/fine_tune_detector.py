"""Generate complete Cityscapes pseudo-labels and fine-tune YOLO26s-sem."""
import argparse, csv, gc, json, random, sys, subprocess, time, os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from pathlib import Path
import numpy as np
from PIL import Image
from mlp_pipeline import sessions_under, choose_device, announce
from detector_benchmark import CITY_NAMES

TEACHERS = (
    "facebook/mask2former-swin-large-cityscapes-semantic",
    "nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
    "facebook/mask2former-swin-large-mapillary-vistas-semantic",
)
GROUPS = {"road":([0],.93),"vehicles":(list(range(13,19)),.70),
          "sidewalk":([1],.70),"person":([11],.70),"fence":([4],.70),
          "wall":([3],.60),"pole":([5],.60),"traffic light":([6],.60),
          "traffic sign":([7],.60),"rider":([12],.60)}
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

def agreement(a,b):
    scores={}
    for name,(ids,threshold) in GROUPS.items():
        x,y=np.isin(a,ids),np.isin(b,ids)
        union=np.count_nonzero(x|y)
        scores[name]=float(np.count_nonzero(x&y)/union) if union else 1.
    return all(scores[n]>=v[1] for n,v in GROUPS.items()),scores

def load_teacher(name,device):
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation, SegformerForSemanticSegmentation
    processor=AutoImageProcessor.from_pretrained(name)
    cls=SegformerForSemanticSegmentation if "segformer" in name else Mask2FormerForUniversalSegmentation
    model=cls.from_pretrained(name).eval().to(device)
    return [processor,model,mapping(model.config),device]

def predict(teacher,image,device):
    import torch
    processor,model,lut,actual_device=teacher
    inputs=processor(images=image,return_tensors="pt")
    def run(target):
        with torch.inference_mode():
            result=model(**{k:v.to(target) for k,v in inputs.items()})
            mask=processor.post_process_semantic_segmentation(result,target_sizes=[(image.height,image.width)])[0]
        return lut[mask.cpu().numpy()]
    try:
        return run(actual_device)
    except (RuntimeError, NotImplementedError) as exc:
        if actual_device != "mps":
            raise
        announce("info",message=f"Teacher {model.config._name_or_path} falling back to CPU: {exc}")
    model.to("cpu")
    teacher[3]="cpu"
    torch.mps.empty_cache()
    return run("cpu")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True);p.add_argument("--output",required=True)
    p.add_argument("--count",type=int,default=1000);p.add_argument("--epochs",type=int,default=30)
    args=p.parse_args()
    if not 200<=args.count<=2000: p.error("count must be 200–2000")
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
            while groups and count<target:
                for group in list(groups):
                    if count>=target: break
                    if not group: groups.remove(group);continue
                    path=group.pop();attempt+=1;checked+=1
                    with Image.open(path) as source: image=source.convert("RGB")
                    primary=predict(teachers[0],image,teacher_device)
                    ok1,s1=agreement(primary,predict(teachers[1],image,teacher_device))
                    ok2,s2=agreement(primary,predict(teachers[2],image,teacher_device)) if ok1 else (False,{})
                    if ok1 and ok2 and np.all(primary<19) and np.any(primary==0):
                        stem=f"{count:06d}"
                        image.save(data/"images"/split/(stem+".png"))
                        Image.fromarray(primary).save(data/"masks"/split/(stem+".png"))
                        log.write(json.dumps({"split":split,"stem":stem,"source":str(path),"agreement":[s1,s2]})+"\n");log.flush()
                        count+=1;accepted+=1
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
    model.train(data=str(config),imgsz=256,epochs=args.epochs,batch=16,device=device,
                workers=0,lr0=.0005,optimizer="AdamW",project=str(root),name="student",exist_ok=True)
    best=Path(model.trainer.best)
    if not best.is_file(): raise RuntimeError("Training did not produce best.pt")
    announce("info",message=f"Fine-tuned weights: {best}")
if __name__=="__main__": main()
