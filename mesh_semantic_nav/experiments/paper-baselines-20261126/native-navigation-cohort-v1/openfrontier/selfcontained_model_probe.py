"""Exercise the pinned local VLM on one frozen real frame using CPU, with outbound network disabled."""
import os,sys,ipaddress,json,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel,AutoTokenizer

ROOT=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
up=ROOT/"OpenFrontier-main"
sys.path.insert(0,str(up))
from vlm.inference_internvl import InferenceInternVL
loc=up/"OpenGVLab/InternVL3-2B"
def no_network(event,args):
    if event=="socket.connect": raise PermissionError("network disabled in local probe")
sys.addaudithook(no_network)
state=json.loads((loc/"frozen-revision.json").read_text())
assert state["revision"]=="899155015275a9b7338c7f4677e19c784e0e5a21"
start=time.perf_counter()
torch.set_num_threads(4)
torch.manual_seed(20261126)
tokenizer=AutoTokenizer.from_pretrained(str(loc),trust_remote_code=True,use_fast=False,local_files_only=True)
model=AutoModel.from_pretrained(str(loc),torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
    use_flash_attn=False,trust_remote_code=True,local_files_only=True).eval()
image=Image.open(ROOT/"component-probes/hssd-first.png").convert("RGB")
prep=object.__new__(InferenceInternVL)
pixels=prep._load_image(image,max_num=12).to(torch.bfloat16)
with torch.inference_mode():
    prompt="<image>\nIs a bed visible in this image? Answer with one word, yes or no."
    answer=model.chat(tokenizer,pixels,prompt,dict(max_new_tokens=8,do_sample=False))
data=dict(model=state["repo"],revision=state["revision"],device="cpu",data="hssd",key="102816036/24",
          image_shape=list(np.asarray(image).shape),model_input_shape=list(pixels.shape),
          output=answer,seconds=time.perf_counter()-start,native_episodes_completed=0,
          probe="single visual answer, no waypoint or stopping evaluation")
p=Path(__file__).resolve().parent/"internvl-image-probe.json"
p.write_text(json.dumps(data,indent=2))
print(json.dumps(data),flush=True)
