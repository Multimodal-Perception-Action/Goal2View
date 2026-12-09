import sys, os, importlib, json
from pathlib import Path
W=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
repo=W/"OpenFrontier-main"
sys.path[:0]=[str(repo/"third_party/sam3"),str(repo)]
rows={"python":sys.version,"runtime":sys.executable}
for name in ("torch","torchvision","transformers","einops","timm","cv2","PIL","flask","sam3.model_builder",
             "sam3.model.sam3_image_processor","vlm.inference_internvl","vlm.inference_llava","vlm.inference_gemma3"):
    try:
        m=importlib.import_module(name)
        rows[name]=getattr(m,"__version__","ok")
    except Exception as err:
        rows[name]=repr(err)
print(json.dumps(rows,indent=2))
