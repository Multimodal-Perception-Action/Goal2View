"""Audit author-required assets and environment without reading credential values into logs."""
import importlib.util
import json
import os
from pathlib import Path
import urllib.request
import urllib.error
import concurrent.futures
import time
HERE = Path(__file__).resolve().parent
W = Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
CHECKS = {
 "frontiernet_author_google": "https://drive.usercontent.google.com/download?id=11SugqEg3LR2voKdLvq9Xe_zch10ek006&export=download&confirm=t",
 "frontiernet_author_google_drive": "https://drive.google.com/uc?export=download&id=11SugqEg3LR2voKdLvq9Xe_zch10ek006",
 "sam3_official_weights": "https://huggingface.co/facebook/sam3/resolve/main/sam3.pt",
 "pointnav_weights": "https://raw.githubusercontent.com/bdaiinstitute/vlfm/refs/heads/main/data/pointnav_weights.pth",
}
def probe(item):
    key, url = item
    req = urllib.request.Request(url, headers={"Range":"bytes=0-1023", "User-Agent":"Mozilla/5.0"})
    token = None
    if key=="sam3_official_weights":
        p = Path.home()/".cache/huggingface/token"
        token = os.getenv("HF_TOKEN") or (p.read_text().strip() if p.exists() else None)
        if token: req.add_header("Authorization","Bearer "+token)
    try:
        with urllib.request.urlopen(req, timeout=12) as f:
            sample = f.read(1024)
            return key, {"status":f.status,"type":f.headers.get("Content-Type"),"sample_bytes":len(sample),"looks_html":b"<html" in sample.lower() or b"<!doctype" in sample.lower()}
    except (urllib.error.URLError, TimeoutError,OSError) as exc:
        return key, {"error_type":type(exc).__name__,"message":str(exc)}
def main():
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        probes=dict(pool.map(probe, CHECKS.items()))
    packages={n:importlib.util.find_spec(n) is not None for n in ["torch","open3d","habitat","habitat_sim","pywavemap","albumentations","segmentation_models_pytorch","hdbscan","cv2","sam3"]}
    out={"checks":probes,"packages":packages,"has_google_api_key":any(os.getenv(k) for k in ["GEMINI_API_KEY","GOOGLE_API_KEY"]),
         "has_hf_auth":bool(os.getenv("HF_TOKEN") or (Path.home()/".cache/huggingface/token").is_file()),"time":time.time()}
    print(json.dumps(out, indent=2));(HERE/"resource-audit.json").write_text(json.dumps(out,indent=2))
if __name__ == "__main__": main()
