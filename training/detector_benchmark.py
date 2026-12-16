"""Compare frozen driving detectors on a reproducible shared sample."""
import argparse, csv, json, random, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image
from mlp_pipeline import (load_detector, choose_device, encode_boxes, road_boundaries,
                          save_detection_preview, announce, sessions_under, PIDNetAdapter)

MODELS = ("pidnet", "fastscnn", "bisenetv2", "yolop", "yolopv2")

class MMSegAdapter:
    def __init__(self, name, device):
        from mmseg.apis import init_model
        root = Path.home()/".cache/gameainet/models"/name
        configs = sorted(root.glob("*.py"))
        weights = sorted(root.glob("*.pth"))
        if len(configs)!=1 or len(weights)!=1:
            raise RuntimeError(f"Place one MMSeg config and checkpoint in {root}; see training/BENCHMARK.md")
        self.model = init_model(str(configs[0]), str(weights[0]), device=device)
        self.objects = PIDNetAdapter.object_batch.__get__(self)
        from ultralytics import YOLO
        self.objects_model = YOLO("yolo11n.pt")
        self.names = list(self.objects_model.names.values())
    def detect(self, frame, conf, device):
        import cv2
        from mmseg.apis import inference_model
        from concurrent.futures import ThreadPoolExecutor
        def segment():
            small = cv2.resize(frame,(256,256))[:,:,::-1].copy()
            labels = inference_model(self.model, small).pred_sem_seg.data.squeeze().cpu().numpy()
            return cv2.resize((labels==0).astype("uint8"),(frame.shape[1],frame.shape[0]),interpolation=cv2.INTER_NEAREST)
        def objects():
            p=self.objects_model.predict(frame[:,:,::-1].copy(),imgsz=256,conf=conf,device=device,verbose=False)[0]
            return [(int(k),float(s),*xy) for k,s,xy in zip(p.boxes.cls.cpu().tolist(),p.boxes.conf.cpu().tolist(),p.boxes.xyxy.cpu().tolist())]
        with ThreadPoolExecutor(2) as pool:
            future=pool.submit(segment)
            boxes=objects()
            self.last_mask=future.result()
        return boxes,road_boundaries(self.last_mask,boxes)

class YOLOPAdapter:
    names=["vehicle"]
    def __init__(self, device):
        import torch
        self.model=torch.hub.load("hustvl/yolop","yolop",pretrained=True,trust_repo=True).eval().to(device)
    def detect(self, frame, conf, device):
        import torch, cv2
        from torchvision.ops import nms
        h,w=frame.shape[:2]
        x=torch.from_numpy(cv2.resize(frame,(640,640)).copy()).permute(2,0,1)[None].float().to(device)/255
        with torch.inference_mode():
            det,area,lane=self.model(x)
        pred=det[0][0].float().cpu()
        scores=pred[:,4]*pred[:,5]
        keep=scores>=conf
        pred,scores=pred[keep],scores[keep]
        xy=pred[:,:2]; wh=pred[:,2:4]
        coords=torch.cat((xy-wh/2,xy+wh/2),1)
        boxes=[(0,float(scores[i]),*(coords[i]*torch.tensor([w/640,h/640,w/640,h/640])).tolist()) for i in nms(coords,scores,.45).tolist()]
        self.last_mask=cv2.resize((area[0].argmax(0).cpu().numpy()==1).astype("uint8"),(w,h),interpolation=cv2.INTER_NEAREST)
        return boxes,road_boundaries(self.last_mask,boxes)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True); p.add_argument("--output",required=True)
    p.add_argument("--confidence",type=float,default=.25)
    p.add_argument("--count",type=int,default=200); p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    files=[]
    for session in sessions_under(Path(args.dataset)):
        with (session/"frames.csv").open(newline="",encoding="utf-8-sig") as f:
            files.extend(session/r["file"] for r in csv.DictReader(f) if r.get("file") and (session/r["file"]).is_file())
    files=sorted(set(files))
    if not files: raise RuntimeError("No recorded frames found")
    files=random.Random(args.seed).sample(files,min(args.count,len(files)))
    (out/"sample.json").write_text(json.dumps([str(f) for f in files],indent=2))
    device=choose_device(); models={}; failures={}; timings={}
    def decode(path):
        with Image.open(path) as im: return np.array(im.convert("RGB"))
    def sync():
        import torch
        if device=="mps": torch.mps.synchronize()
        elif device=="cuda": torch.cuda.synchronize()
    first=decode(files[0])
    for name in MODELS:
        announce("info",message="Loading "+name)
        try:
            if name in ("fastscnn","bisenetv2"): model=MMSegAdapter(name,device)
            elif name=="yolop": model=YOLOPAdapter(device)
            else: model,_=load_detector(name)
            model.detect(first,args.confidence,device);sync()
            models[name]=model;timings[name]=[]
        except Exception as e:
            failures[name]=str(e);announce("info",message=name+": "+str(e))
    for i,path in enumerate(files):
        frame=decode(path); folder=out/f"{i:04d}";folder.mkdir(exist_ok=True)
        Image.fromarray(frame).save(folder/"original.jpg")
        for name,model in list(models.items()):
            try:
                sync(); start=time.perf_counter()
                boxes,road=model.detect(frame,args.confidence,device);sync()
                elapsed=(time.perf_counter()-start)*1000;timings[name].append(elapsed)
                overlay=frame.copy(); mask=model.last_mask.astype(bool)
                overlay[mask]=(overlay[mask]*.65+np.array([0,255,0])*.35).astype("uint8")
                vector=np.concatenate((encode_boxes(boxes,frame.shape[1],frame.shape[0],len(model.names)),road))
                save_detection_preview(overlay,vector,model.names,folder/(name+".jpg"))
            except Exception as e:
                failures[name]=str(e);del models[name];announce("info",message=name+": "+str(e))
        stats={n:{"mean_ms":float(np.mean(t)),"p95_ms":float(np.percentile(t,95)),"fps":1000/float(np.mean(t)),"count":len(t)} for n,t in timings.items() if t}
        report={"index":i,"total":len(files),"stats":stats,"errors":failures,"folder":str(folder)}
        (out/"report.json").write_text(json.dumps(report,indent=2))
        announce("frame",**report)
    announce("done",message="Benchmark complete")
if __name__=="__main__": main()
