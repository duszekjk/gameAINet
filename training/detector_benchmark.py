"""Compare YOLOPv2 and YOLO26 Cityscapes semantic models."""
import argparse, csv, json, random, time
from concurrent.futures import ThreadPoolExecutor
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

CITY_NAMES = ("road","sidewalk","building","wall","fence","pole","traffic light",
              "traffic sign","vegetation","terrain","sky","person","rider","car",
              "truck","bus","train","motorcycle","bicycle")
SEM_CLASSES = (3,4,5,6,7,11,12,13,14,15,16,17,18)
SEM_COLORS = {1:(180,90,180),3:(140,140,140),4:(190,140,90),5:(255,180,0),
              6:(255,50,50),7:(255,230,0),11:(255,100,180),12:(200,70,200),
              13:(50,110,255),14:(30,80,220),15:(70,170,255),16:(80,70,220),
              17:(0,210,210),18:(0,180,180)}

class SemanticVariant:
    def __init__(self, model, detector, pool, size):
        self.model = model
        self.detector = detector
        self.pool = pool
        self.size = size
        self.names = detector.names

    def objects(self, frame, conf, device):
        result = self.detector.predict(np.ascontiguousarray(frame[:,:,::-1]), imgsz=512,
                                       rect=False, conf=conf, device=device, verbose=False)[0]
        return [(int(k),float(s),*map(float,xy)) for xy,k,s in zip(
            result.boxes.xyxy.cpu().numpy(),result.boxes.cls.cpu().numpy(),result.boxes.conf.cpu().numpy())]

    def detect(self, frame, conf, device):
        future = self.pool.submit(self.objects,frame,conf,device)
        try:
            self.segment(frame,device)
        finally:
            boxes = future.result()
        self.raw_road = self.labels == 0
        self.last_mask = self.raw_road | (self.labels == 13)
        # Use the complete road/car union for geometry; obstacles are separate boxes.
        return boxes,road_boundaries(self.last_mask,boxes)

    def segment(self, frame, device):
        import cv2
        h,w = frame.shape[:2]
        # Ultralytics expects BGR arrays; explicit square input avoids auto padding.
        small = cv2.resize(frame,(self.size,self.size),
                           interpolation=cv2.INTER_AREA if self.size<=min(h,w) else cv2.INTER_LINEAR)
        result = self.model.predict(np.ascontiguousarray(small[:,:,::-1]),
                                    imgsz=self.size, rect=False, device=device, verbose=False)[0]
        semantic = getattr(result,"semantic_mask",None)
        if semantic is None:
            raise RuntimeError("Installed Ultralytics does not return semantic_mask; upgrade Ultralytics.")
        labels = semantic.data.detach().cpu().numpy()
        if labels.ndim != 2 or labels.shape != (self.size,self.size):
            raise RuntimeError(f"Unexpected semantic mask shape: {labels.shape}")
        names = result.names
        actual = tuple(str(names[i]).lower() for i in range(len(names)))
        if actual != CITY_NAMES:
            raise RuntimeError(f"Unexpected Cityscapes vocabulary: {actual}")
        self.native_labels = labels.astype(np.uint8)
        self.labels = cv2.resize(labels.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
    def preview(self, frame, boxes, road, path):
        from PIL import ImageDraw, ImageFont
        overlay = frame.copy()
        for k,color in {0:(0,255,0),**SEM_COLORS}.items():
            mask = (self.labels == k) & ~self.last_mask if k != 0 else self.last_mask
            overlay[mask] = (overlay[mask]*.65+np.array(color)*.35).astype(np.uint8)
        # Reuse road geometry drawing without fake confidence labels or 15-box cap.
        vector = np.concatenate((encode_boxes([],frame.shape[1],frame.shape[0],len(self.names)),road))
        save_detection_preview(overlay,vector,self.names,path)
        with Image.open(path) as source:
            image = source.copy()
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        sx,sy = image.width/frame.shape[1],image.height/frame.shape[0]
        for k,score,x1,y1,x2,y2 in boxes:
            x1,y1,x2,y2 = x1*sx,y1*sy,x2*sx,y2*sy
            draw.rectangle((x1,y1,x2,y2),outline='#00ff80',width=1)
            draw.text((x1,max(0,y1-10)),f'{self.names[k]} {score:.0%}',fill="white",font=font,stroke_width=1,stroke_fill="black")
        image.save(path,quality=90)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True); p.add_argument("--output",required=True)
    p.add_argument("--confidence",type=float,default=.25)
    p.add_argument("--count",type=int,default=200); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--fine-tuned-root",type=Path)
    p.add_argument("--fine-tuned-weights",type=Path)
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    files=[]
    root=Path(args.dataset).expanduser().resolve()
    sessions=sessions_under(root)
    announce("info",message=f"Scanning {root}: {len(sessions)} session manifests")
    missing=0
    for session in sessions:
        with (session/"frames.csv").open(newline="",encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                name=row.get("file","")
                if not name: continue
                path=session/name.replace("\\","/")
                if path.is_file(): files.append(path)
                else: missing+=1
    files=sorted(set(files))
    if not files:
        message=f"No recorded images found in {root}; {len(sessions)} manifests, {missing} missing image paths"
        announce("error",message=message)
        raise RuntimeError(message)
    files=random.Random(args.seed).sample(files,min(args.count,len(files)))
    announce("benchmark_ready",total=len(files),sessions=len(sessions),missing=missing,message=f"Found {len(files)} sampled images; loading detectors")
    (out/"sample.json").write_text(json.dumps([str(f) for f in files],indent=2))
    device=choose_device(); models={}; failures={}; timings={}; resolutions={}
    def decode(path):
        with Image.open(path) as im: return np.array(im.convert("RGB"))
    def sync():
        import torch
        if device=="mps": torch.mps.synchronize()
        elif device=="cuda": torch.cuda.synchronize()
    first=decode(files[0])
    pool = ThreadPoolExecutor(max_workers=1)
    detector = None
    detector_error = None
    try:
        from ultralytics import YOLO
        detector = YOLO("yolo26n.pt",task="detect")
    except Exception as e:
        detector_error = str(e)
    checkpoints=sorted(args.fine_tuned_root.glob("*/student/weights/best.pt"),reverse=True) if args.fine_tuned_root else []
    fine_tuned=args.fine_tuned_weights or (checkpoints[0] if checkpoints else None)
    if fine_tuned:
        announce("info",message=f"Benchmarking fine-tuned checkpoint: {fine_tuned}")
    for variant in ("s","ft"):
        names = [f"sem{variant}{size}" for size in (256,)]
        try:
            if detector is None: raise RuntimeError(detector_error)
            from ultralytics import YOLO
            announce("info",message=f"Loading YOLO26{variant}-sem")
            if variant=="ft" and fine_tuned is None:
                raise RuntimeError("No fine-tuned checkpoint yet")
            semantic_model = YOLO(str(fine_tuned) if variant=="ft" else f"yolo26{variant}-sem.pt",task="semantic")
        except Exception as e:
            for name in names: failures[name]=str(e)
            continue
        for size,name in zip((256,),names):
            resolutions[name]=f"{size} × {size} · YOLO26n boxes at 512"
            try:
                model=SemanticVariant(semantic_model,detector,pool,size)
                model.detect(first,args.confidence,device);sync()
                models[name]=model;timings[name]=[]
            except Exception as e:
                failures[name]=str(e)
    if not models:
        message="No detector initialized: "+json.dumps(failures)
        announce("error",message=message)
        raise RuntimeError(message)
    for i,path in enumerate(files):
        frame=decode(path); folder=out/f"{i:04d}";folder.mkdir(exist_ok=True)
        Image.fromarray(frame).save(folder/"original.jpg")
        for name,model in list(models.items()):
            try:
                sync(); start=time.perf_counter()
                boxes,road=model.detect(frame,args.confidence,device);sync()
                elapsed=(time.perf_counter()-start)*1000;timings[name].append(elapsed)
                if isinstance(model,SemanticVariant):
                    model.preview(frame,boxes,road,folder/(name+".jpg"))
                    # Save unmerged road as a second view for direct comparison.
                    merged = model.last_mask
                    try:
                        model.last_mask = model.raw_road
                        model.preview(frame,boxes,road_boundaries(model.raw_road,boxes),folder/(name+"_raw.jpg"))
                    finally:
                        model.last_mask = merged
                    continue
                overlay=frame.copy(); mask=model.last_mask.astype(bool)
                overlay[mask]=(overlay[mask]*.65+np.array([0,255,0])*.35).astype("uint8")
                vector=np.concatenate((encode_boxes(boxes,frame.shape[1],frame.shape[0],len(model.names)),road))
                save_detection_preview(overlay,vector,model.names,folder/(name+".jpg"))
            except Exception as e:
                failures[name]=str(e);del models[name];announce("info",message=name+": "+str(e))
        stats={n:{"mean_ms":float(np.mean(t)),"p95_ms":float(np.percentile(t,95)),"fps":1000/float(np.mean(t)),"count":len(t)} for n,t in timings.items() if t}
        report={"index":i,"completed":i+1,"total":len(files),"resolutions":resolutions,"stats":stats,"errors":failures,"folder":str(folder)}
        (out/"report.json").write_text(json.dumps(report,indent=2))
        announce("frame",**report)
    pool.shutdown(wait=True)
    announce("done",message="Benchmark complete")
def education_segment():
    import cv2, torch
    from ultralytics import YOLO
    p=argparse.ArgumentParser()
    p.add_argument("--education-frame", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--fine-tuned-root", required=True, type=Path)
    args=p.parse_args()
    checkpoints=sorted(args.fine_tuned_root.glob("*/student/weights/best.pt"),reverse=True)
    if not checkpoints:
        bundled = Path(__file__).resolve().parents[1] / "models" / "yolo26s-sem-driving-v1.pt"
        if bundled.is_file(): checkpoints = [bundled]
        else: raise RuntimeError("No fine-tuned checkpoint found; fine-tune in Benchmark first.")
    model=YOLO(str(checkpoints[0]),task="semantic")
    device=choose_device()
    with Image.open(args.education_frame) as im:
        frame=np.array(im.convert("RGB"))
    variant=SemanticVariant.__new__(SemanticVariant)
    variant.model=model; variant.size=256
    start=time.perf_counter()
    variant.segment(frame,device)
    if device=="mps": torch.mps.synchronize()
    elif device=="cuda": torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)*1000
    # Preserve native mask directly instead of round-tripping through source resolution.
    labels=variant.native_labels
    colors=[(128,64,128),(244,35,232),(70,70,70),(102,102,156),(190,153,153),(153,153,153),(250,170,30),(220,220,0),(107,142,35),(152,251,152),(70,130,180),(220,20,60),(255,0,0),(0,0,142),(0,0,70),(0,60,100),(0,80,100),(0,0,230),(119,11,32)]
    args.output.mkdir(parents=True,exist_ok=True)
    Image.fromarray(frame).save(args.output/"original.png")
    Image.fromarray(np.asarray(colors,dtype=np.uint8)[labels]).save(args.output/"mask.png")
    (args.output/"result.json").write_text(json.dumps(dict(width=256,height=256,labels=labels.flatten().tolist(),names=CITY_NAMES,colors=colors,ms=elapsed,checkpoint=str(checkpoints[0]))))

if __name__=="__main__":
    import sys
    if "--education-frame" in sys.argv: education_segment()
    else: main()

