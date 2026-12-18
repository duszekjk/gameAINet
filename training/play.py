#!/usr/bin/env python3
"""Persistent GameAINet inference worker. JSON lines stdin/stdout.

Request: {"image": "/absolute/path.jpg", "held_keys":[...], "held_buttons":[...],
          "cursor":[x,y], "history":[{"code":"k13","down":true,"age":0.1}]}
Response: {"actions":[{"kind":"key","code":13,"down":true,"delay":0.1}, ...]}
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from speed_ocr import load_region, read_speed, speed_features

import numpy as np
import torch
from PIL import Image


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--key-threshold",type=float,default=0.7)
    parser.add_argument("--exclusive-keys", action="store_true")
    parser.add_argument("--force-key", action="store_true")
    parser.add_argument("--speed-limit", type=float, default=50.0)
    parser.add_argument("--recovery-wait", type=float, default=15.0)
    parser.add_argument("--recovery-pulse", type=float, default=0.5)
    args=parser.parse_args()
    if not (0 <= args.speed_limit <= 400 and 0 <= args.recovery_wait <= 300 and 0 < args.recovery_pulse <= 5):
        parser.error("Invalid driving assistance settings")
    if not 0 <= args.key_threshold <= 1:
        parser.error("--key-threshold must be in [0,1]")
    device=torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    if checkpoint.get("mode") == "simple":
        from simple_vision import worker as simple_worker
        simple_worker(checkpoint, args.key_threshold, exclusive=args.exclusive_keys, force_key=args.force_key)
        return
    if checkpoint.get("mode") == "mlp":
        from mlp_pipeline import worker as mlp_worker
        mlp_worker(args.checkpoint, threshold=args.key_threshold, exclusive=args.exclusive_keys, force_key=args.force_key, speed_limit=args.speed_limit, recovery_wait=args.recovery_wait, recovery_pulse=args.recovery_pulse)
        return
    from train import Model
    vocab=checkpoint["vocab"]
    widths=checkpoint.get("architecture_widths",{})
    model=Model(checkpoint["backbone"],len(vocab),pretrained=checkpoint.get("pretrained",False),
                visual_projection=checkpoint.get("visual_projection",False),
                unified_controls=checkpoint.get("unified_controls",False),
                fusion_width=widths.get("fusion",4096),action_width=widths.get("action",1024),
                summary_width=widths.get("summary",1024),speed_input=checkpoint.get("speed_input",False),speed_output=checkpoint.get("speed_output",False)).to(device)
    try:
        model.load_state_dict(checkpoint["model"])
    except RuntimeError as error:
        raise RuntimeError("Checkpoint architecture is incompatible with action-history feedback; retrain the model.") from error
    model.state_clip=checkpoint.get("state_clip",1.0)
    model.future_enabled=False
    model.eval()
    state=torch.zeros(1,8192,device=device)
    memory=deque(maxlen=40)
    features=deque(maxlen=1000)
    times=deque(maxlen=1000)
    vocab_index={key:i for i,key in enumerate(vocab)}
    mouse_mode=checkpoint.get("mouse_mode","cursor")
    previous_k=None
    previous_m=None

    def tensor(image,size):
        pixels=np.asarray(image.resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32)/255
        return torch.from_numpy(pixels.transpose(2,0,1).copy()).unsqueeze(0).to(device)

    print(json.dumps({"kind":"ready","mouse_mode":mouse_mode,"keys":[int(k[1:]) for k in vocab if k.startswith("k")]}),flush=True)
    from speed_ocr import TemporalSpeedFilter
    speed_filter = TemporalSpeedFilter()
    filter_session = None
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if request.get("kind")=="reset":
                speed_filter = TemporalSpeedFilter()
                filter_session = None
                state=torch.zeros_like(state)
                memory.clear()
                if not request.get("preserve_visual_history", False):
                    features.clear()
                    times.clear()
                previous_k=None
                previous_m=None
                print(json.dumps({"kind":"reset"}),flush=True)
                continue
            with Image.open(request["image"]) as source:
                image=source.convert("RGB")
            speed = None
            if request.get("speed_session"):
                try:
                    region = load_region(Path(request["speed_session"]))
                    speed = read_speed(np.asarray(image), region)
                except Exception as error:
                    print(f"Speed OCR failed: {error}", file=sys.stderr, flush=True)
            current_session = request.get("speed_session")
            if current_session != filter_session:
                speed_filter = TemporalSpeedFilter()
                filter_session = current_session
            raw_speed = speed
            speed = speed_filter.update(speed) if current_session else None
            speed_tensor = torch.from_numpy(speed_features(speed)).unsqueeze(0).to(device)
            now=time.monotonic()
            current=tensor(image,224)
            # Reuse the encoder output captured at each earlier prediction.
            # No historical images are retained, resized, or re-encoded.
            zero=torch.zeros(1,model.frame[0].in_features,device=device)
            previous_feature=features[-1] if features else zero
            older2_feature=features[-2] if len(features)>=2 else previous_feature
            older3_feature=features[-3] if len(features)>=3 else previous_feature
            long_features=[]
            for k in range(1,21):
                target=now-180.0*k*(k+1)/(20*21)
                index=next((i for i in range(len(times)-1,-1,-1) if times[i]<=target),None)
                long_features.append(features[index] if index is not None else zero)
            historical_features=(previous_feature,older2_feature,older3_feature,
                                 torch.stack([x[0] for x in long_features]).unsqueeze(0))
            history=np.zeros((20,4),dtype=np.float32)
            for i,event in enumerate(request.get("history",[])[-20:]):
                history[i]=[vocab_index.get(event.get("code"),1)/max(1,len(vocab)),
                            float(event.get("down",False)),max(-1.,-float(event.get("age",0))/10),1.]
            mouse_history=np.zeros((20,4),dtype=np.float32)
            for i,event in enumerate(request.get("mouse_history",[])[-20:]):
                mouse_history[i]=[float(event.get("dx",0)),float(event.get("dy",0)),
                                  max(-1.,-float(event.get("age",0))/10),1.]
            held=torch.zeros(1,len(vocab),device=device)
            for code in request.get("held_keys",[]):
                held[0,vocab_index.get("k"+str(code),1)]=1
            for code in request.get("held_buttons",[]):
                held[0,vocab_index.get("b"+str(code),1)]=1
            cursor=request.get("cursor",[0.5,0.5])
            delayed=[memory[-lag] if len(memory)>=lag else torch.zeros_like(state) for lag in (10,20,40)]
            with torch.inference_mode():
                k,m,next_state,_=model(current,current,
                    current,current,current.unsqueeze(1).expand(-1,20,-1,-1,-1),
                    torch.from_numpy(history.flatten()).unsqueeze(0).to(device),
                    held,torch.tensor([cursor],dtype=torch.float32,device=device),
                    state,delayed,mouse_history=torch.from_numpy(mouse_history.flatten()).unsqueeze(0).to(device),
                    previous_keyboard=previous_k,previous_mouse=previous_m,
                    historical_features=historical_features,speed=speed_tensor)
                encoded_current=model.last_current_feature
            previous_k=k.detach()
            previous_m=m.detach()
            state=next_state.detach()
            memory.append(state)
            features.append(encoded_current)
            times.append(now)
            actions=[]
            elapsed=0.0
            key_predictions=k[0].detach().cpu()
            key_count=0
            key_scores={str(int(k[1:])):0.0 for k in vocab if k.startswith("k")}
            for row in key_predictions:
                scores=(torch.softmax(row[:3],dim=0) if checkpoint.get("loss")=="composite" else torch.sigmoid(row[:3]))
                identities=torch.softmax(row[3:3+len(vocab)],dim=0)
                for j,code in enumerate(vocab):
                    if code.startswith("k"):
                        key_scores[str(int(code[1:]))]=max(key_scores[str(int(code[1:]))],float(scores[1]*identities[j]*torch.sigmoid(row[4+len(vocab)])))
                typ=int(scores.argmax().item())
                if typ==0: break
                if float(scores[typ]) < args.key_threshold: continue
                identity=int(row[3:3+len(vocab)].argmax().item())
                code=vocab[identity]
                if (typ==1 and not code.startswith("k")) or (typ==2 and not code.startswith("b")):
                    continue
                # Start the first transition immediately, then retain learned
                # inter-action timing instead of collapsing every event to t=0.
                predicted_interval = max(0.0, float(torch.sigmoid(row[3+len(vocab)]).item()) * 10)
                elapsed = 0.0 if key_count == 0 else elapsed + predicted_interval
                key_count += 1
                actions.append({"kind":"key" if typ==1 else "button",
                                "code":int(code[1:]),"confidence":float(scores[typ].item()),"down":bool(torch.sigmoid(row[4+len(vocab)]).item()>=0.5),
                                "delay":elapsed})
            elapsed=0.0
            mouse_rows=m[0].detach().cpu()
            mouse_first_probability=float(torch.sigmoid(mouse_rows[0,3]).item())
            mouse_first_delay=float(torch.sigmoid(mouse_rows[0,0]).item())*10
            mouse_count=0
            for row in mouse_rows:
                if float(torch.sigmoid(row[3]).item())<0.5: break
                # The first movement is immediate; later movements retain their
                # predicted spacing, rather than all being assigned t=0.
                elapsed = 0.0 if mouse_count == 0 else elapsed + max(0.0,float(torch.sigmoid(row[0]).item())*10)
                mouse_count+=1
                actions.append({"kind":"move","dx":float(torch.tanh(row[1]).item()),
                                "dy":float(torch.tanh(row[2]).item()),"delay":elapsed})
            print(json.dumps({"kind":"prediction","speed_kmh":speed,"predicted_speed_kmh":float(model.predicted_speed[0].item()*200) if model.predicted_speed is not None else None,"speed_status":"OCR valid" if speed is not None else "Speed unavailable","actions":actions,"key_probabilities":key_scores,"desired_keys":[a["code"] for a in actions if a["kind"]=="key" and a["down"]],"mouse_probability":mouse_first_probability,"mouse_raw_delay":mouse_first_delay,"mouse_count":mouse_count}),flush=True)
        except Exception as error:
            print(json.dumps({"kind":"error","message":str(error)}),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        import traceback
        print(json.dumps({"kind":"error","message":f"{type(error).__name__}: {error}"}),flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
