"""Audit matching upstream DovSG assets in user-owned 106 model/cache locations."""
import hashlib
import json
import os
from pathlib import Path


base=Path("/amax/lijingxuan/glmap-runtime")
search=[base/p for p in ("model-cache","hovsg-reproduction-20261110","ovo-reproduction-20261110",
    "hsgm-official033-20261110","hsgm-official-check-20261110","ovimap-reproduction-20261110",
    "hsgm-formal-prepare-20261110","mp3d-mesh-gpt-nav-20261111","work","migrate-106-20261104")]
search.extend((Path.home()/".cache/huggingface",Path.home()/".cache/torch",
               Path("/storage/users/lijingxuan/mesh-semantic-nav/datasets")))
targets={
    "vit_h14_laion2b": ("open_clip_pytorch_model.bin","laion2b_s32b_b79k.bin"),
    "sam2_hiera_large": ("sam2_hiera_large.pt",),
    "groundingdino_swint": ("groundingdino_swint_ogc.pth",),
    "ram_swin_large_14m": ("ram_swin_large_14m.pth",),
    "bert_base_uncased": ("bert-base-uncased", "models--google-bert--bert-base-uncased", "models--bert-base-uncased"),
    "superpoint": ("superpoint_v1.pth","superpoint_v1-2f7f900e.pth"),
    "lightglue_superpoint": ("superpoint_lightglue.pth","superpoint_lightglue_v0-1_arxiv-pth",),
    "different_sam": ("sam2.1_hiera_large.pt","sam_vit_h_4b8939.pth")
}
exclude={"env","site-packages",".git","__pycache__","conda-pkgs","scene_datasets","semantic_maps",
         "mp3d","scannet","scans","results","runs","raw","scenes","scenes_datasets","scene_resources",
         "hm3d","objectnav","pointnav","semantics","objects","blobs","assembled","audits"}
found={k:[] for k in targets}
for root in search:
    if not root.is_dir(): continue
    for folder,dirs,files in os.walk(root):
        path=Path(folder)
        if len(path.relative_to(root).parts)>=9: dirs[:]=[]
        dirs[:]=[name for name in dirs if name not in exclude]
        for name in dirs+files:
            for kind,names in targets.items():
                if name.casefold() not in (x.casefold() for x in names):continue
                p=path/name
                if p.is_dir():
                    found[kind].append(dict(path=str(p),members=sorted(x.name for x in p.iterdir())[:35]))
                elif p.is_file():
                    found[kind].append(dict(path=str(p),bytes=p.stat().st_size))
print(json.dumps(dict(roots=[str(r) for r in search if r.is_dir()],found=found),indent=2))
