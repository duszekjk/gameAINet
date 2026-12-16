"""Compare YOLOPv2 input configurations on identical recorded frames."""
import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
from PIL import Image
from mlp_pipeline import (YOLOPv2Adapter, choose_device, encode_boxes, road_boundaries,
                          save_detection_preview, announce, sessions_under)

CONFIGS = {
    "full640": (640,640,False),
    "full512": (512,512,False),
    "full256": (256,256,False),
    "crop256": (256,256,True),
    "crop192": (256,192,True),
    "crop320": (320,224,True),
}

class Variant(YOLOPv2Adapter):
    def __init__(self, base, config):
        self.model = base.model
        self.device = base.device
        self.config = config

    def _prepare(self, frame):
        import torch, cv2
        w,h,_ = self.config
        # Input has already been resized by detect; no square padding.
        assert frame.shape[:2] == (h,w)
        tensor = torch.from_numpy(np.ascontiguousarray(frame.transpose(2,0,1))).unsqueeze(0).float().div_(255)
        return tensor, (h,w,1.,w,h,0,0,(h,w))

    def detect(self, frame, conf, device):
        import cv2
        w,h,crop = self.config
        H,W = frame.shape[:2]
        top = round(H*96/512) if crop else 0
        bottom = H-round(H*64/512) if crop else H
        roi = frame[top:bottom]
        small = cv2.resize(roi,(w,h),interpolation=cv2.INTER_AREA if w<=W and h<=len(roi) else cv2.INTER_LINEAR)
        self.model.to(device)
        self.device = device
        self._failed_device = None
        try:
            boxes,_ = super().detect(small,conf,device)
            if self.device != device:
                raise RuntimeError("Requested accelerator unsupported for this input shape")
        finally:
            if self.device != device:
                self.model.to(device)
                self.device = device
        sx,sy = W/w,(bottom-top)/h
        boxes = [(k,s,max(0,min(W,x1*sx)),max(top,min(bottom,y1*sy+top)),
                  max(0,min(W,x2*sx)),max(top,min(bottom,y2*sy+top)))
                 for k,s,x1,y1,x2,y2 in boxes]
        mask = np.zeros((H,W),dtype=np.uint8)
        mask[top:bottom] = cv2.resize(self.last_mask.astype("uint8"),(W,bottom-top),interpolation=cv2.INTER_NEAREST)
        self.last_mask = mask
        return boxes,road_boundaries(mask,boxes)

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
    device=choose_device(); models={}; failures={}; timings={}; resolutions={}
    def decode(path):
        with Image.open(path) as im: return np.array(im.convert("RGB"))
    def sync():
        import torch
        if device=="mps": torch.mps.synchronize()
        elif device=="cuda": torch.cuda.synchronize()
    first=decode(files[0])
    base=YOLOPv2Adapter()
    base.model.to(device)
    base.device=device
    for name,config in CONFIGS.items():
        announce("info",message="Loading "+name)
        try:
            model=Variant(base,config)
            model.detect(first,args.confidence,device);sync()
            if model.device != device:
                base.model.to(device)
                raise RuntimeError("Requested device unsupported for this input shape")
            w,h,crop=config
            resolutions[name]=f"{w} × {h} · "+("cropped" if crop else "full frame")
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
        report={"index":i,"total":len(files),"resolutions":resolutions,"stats":stats,"errors":failures,"folder":str(folder)}
        (out/"report.json").write_text(json.dumps(report,indent=2))
        announce("frame",**report)
    announce("done",message="Benchmark complete")
if __name__=="__main__": main()
