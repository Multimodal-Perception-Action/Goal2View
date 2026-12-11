"""Start the upstream SAM3/InternVL service locally from prepared model files."""
import argparse
from functools import wraps
import inspect
import ipaddress
import json
import os
from pathlib import Path
import runpy
import sys
import socket

ROOT = Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
UP = ROOT / "OpenFrontier-main"
p = argparse.ArgumentParser()
p.add_argument("model", choices=["sam3", "internvl"])
p.add_argument("--sam3-checkpoint", type=Path)
args = p.parse_args()

def local_net(event, v):
    if event in ("socket.connect","socket.bind") and isinstance(v[1], tuple):
        host = v[1][0]
        if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
            raise PermissionError("Local model services accept loopback only")

os.chdir(UP)
sys.path.insert(0, str(UP))
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
sys.addaudithook(local_net)
from utils import server_wrapper
original_host_agent = server_wrapper.host_agent
def verified_server(server, name, port):
    marker = Path(__file__).resolve().parent / "service-state" / (name+".json")
    marker.parent.mkdir(parents=True,exist_ok=True)
    # Published only after the author's real model has been initialized.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",port))
    proc = Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()
    data = dict(service=name, model=args.model, port=port, pid=os.getpid(), start_ticks=proc[19])
    tmp=marker.with_suffix(".tmp");tmp.write_text(json.dumps(data));tmp.replace(marker)
    try:
        return original_host_agent(server,name,port)
    finally:
        if marker.is_file() and json.loads(marker.read_text())==data:
            marker.unlink()
server_wrapper.host_agent = verified_server
if args.model == "sam3":
    if args.sam3_checkpoint is None or not args.sam3_checkpoint.is_file():
        raise SystemExit("Supply an authorized local SAM3 checkpoint via --sam3-checkpoint.")
    ckpt = args.sam3_checkpoint.resolve()
    sys.path.insert(0, str(UP/"third_party/sam3"))
    from sam3 import model_builder
    original = model_builder.build_sam3_image_model
    signature = inspect.signature(original)
    if "checkpoint_path" not in signature.parameters:
        raise RuntimeError("Unexpected upstream local checkpoint loader")
    @wraps(original)
    def load_local(*argv, **kwargs):
        kwargs["checkpoint_path"] = str(ckpt)
        if "load_from_HF" in signature.parameters:
            kwargs["load_from_HF"] = False
        return original(*argv, **kwargs)
    model_builder.build_sam3_image_model = load_local
    sys.argv = ["sam3_server.py"]
    runpy.run_path("sam3_server.py",run_name="__main__")
else:
    loc = UP / "OpenGVLab/InternVL3-2B"
    manifest=json.loads((loc/"frozen-revision.json").read_bytes())
    if manifest["revision"] != "899155015275a9b7338c7f4677e19c784e0e5a21":
        raise RuntimeError("Unverified local InternVL weights")
    from vlm.inference_internvl import InferenceInternVL
    original = InferenceInternVL.predict
    # Upstream server supplies optional system_prompt; upstream InternVL.predict has two inputs.
    # Original navigation requests use the 'none' default. Preserve the prompt and image.
    @wraps(original)
    def predict(self,image,prompt,system_prompt="none"):
        if system_prompt not in (None,"none"):
            raise ValueError("Unexpected extra system prompt")
        return original(self,image,prompt)
    InferenceInternVL.predict = predict
    sys.argv = ["vlm_server.py","--model","InternVL3-2B"]
    runpy.run_path("vlm_server.py",run_name="__main__")
