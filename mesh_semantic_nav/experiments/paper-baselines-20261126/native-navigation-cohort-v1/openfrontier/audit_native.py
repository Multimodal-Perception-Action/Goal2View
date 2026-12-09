from pathlib import Path
import os, sys, tarfile, hashlib, json, importlib, platform, traceback
H = Path(__file__).resolve().parent
W = Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
O = W / "OpenFrontier-main"
os.chdir(O)
sys.path.insert(0, str(O))
from inference_imports import load_baselines
load_baselines()
def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

data = {"python":platform.python_version(), "packages": {},
        "upstream_pax": tarfile.open(W / "source.complete.tgz").pax_headers,
        "weights": {f.name: {"bytes":f.stat().st_size, "sha256":sha(f)} for f in (W/"assets").glob("*.pth")}}
for name in ("open3d", "pywavemap", "habitat", "torch", "sklearn","google.genai","hdbscan",
             "albumentations", "segmentation_models_pytorch", "nav.pointnav_agent"):
    try:
        mod=importlib.import_module(name)
        data["packages"][name] = {"success":True,"version":str(getattr(mod, "__version__", ""))}
    except Exception as err:
        data["packages"][name] = {"success":False,"error":str(err)}
        if name == "nav.pointnav_agent":
            (H/"logs/policy-import-traceback.txt").write_text(traceback.format_exc())
(H/"runtime-audit.json").write_text(json.dumps(data, indent=2))
print(json.dumps(data,indent=2))
