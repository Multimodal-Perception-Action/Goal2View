"""Verify the local author vision services and native policy checkpoint on a live HSSD frame."""
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
import requests

from native_eval import P, dataset_config, frozen, load_actor, write
import habitat

ids=frozen("hssd","pilot")
scene=next(iter(ids))
ds,cfg=dataset_config("hssd",scene,[ids[scene][0]])
with habitat.Env(config=cfg,dataset=ds) as env:
 env.current_episode=ds.episodes[0]
 o=env.reset()
 image=o["rgb"]
 # Official VLFM serializes RGB arrays using OpenCV JPEG and B64 over loopback.
 ok,jpeg = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,90])
 assert ok
 encoded=base64.b64encode(jpeg.tobytes()).decode()
 result={"key":scene+"/"+ds.episodes[0].episode_id,"image_sha256":hashlib.sha256(image.tobytes()).hexdigest()}
 for name,port,payload in [("gdino",36271,{"caption":"chair . bed ."}),("yolov7",36274,{}),("mobile_sam",36273,{"bbox":[32,32,160,180]})]:
    try:
      resp=requests.post(f"http://127.0.0.1:{port}/{name}",json=dict(image=encoded,**payload),timeout=120)
      resp.raise_for_status()
      parsed=resp.json()
      result[name]={"status":resp.status_code,"out_keys":list(parsed),"response_bytes":len(resp.content)}
    except Exception as exc:
      result[name]={"error":repr(exc)}
    write(P/"components"/"local-one-frame.json",result)
 try:
    actor=load_actor(cfg,"hssd")
    result["pointnav"]={"class":type(actor._pointnav_policy.policy).__qualname__,"parameters":sum(p.numel() for p in actor._pointnav_policy.policy.parameters())}
 except Exception:
    import traceback
    result["pointnav"]={"error":traceback.format_exc()}
 write(P/"components"/"local-one-frame.json",result)
 print(json.dumps(result))
