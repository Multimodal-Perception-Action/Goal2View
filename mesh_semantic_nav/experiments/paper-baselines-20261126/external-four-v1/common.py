"""Coordinate and byte format shared by the four HSSD method adapters."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = json.loads((ROOT / "frozen/freeze.json").read_text())
CATEGORIES = CONFIG["categories"]
FRAMES = ROOT / "clio-batch/hssd-frames-v1"

def scenes(split):
    if split == "pilot":
        return list(CONFIG["smoke_scenes"])
    source = ROOT / "frozen/policy-inputs.jsonl"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == CONFIG["files_sha256"][source.name]
    return sorted({json.loads(line)["scene"] for line in source.read_text().splitlines()})

def frames(scene):
    folder = FRAMES / scene
    listing = json.loads((folder/"manifest.json").read_bytes())
    assert len(listing["frames"]) == 16
    for info in listing["frames"]:
        path = folder/info["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            yield dict(arrays)

def backproject(frame, rows, cols):
    depth=frame["depth"][rows,cols]
    k=frame["K"]; pose=frame["camera_to_world"]
    camera=np.column_stack(((cols-k[0,2])*depth/k[0,0],(rows-k[1,2])*depth/k[1,1],depth))
    return camera@pose[:3,:3].T+pose[:3,3],camera

def save_footprints(method,scene,groups,res,metadata):
    """Groups contain category, world-coordinate surface samples and provenance."""
    folder=HERE/"maps"/method
    folder.mkdir(parents=True,exist_ok=True)
    entities=[]; masks={}
    for name,points,extra in groups:
        points=np.asarray(points)
        if len(points)==0: continue
        assert np.isfinite(points).all() and name in CATEGORIES
        xy=np.rint(points[:,[0,2]]/res).astype(int); lo=xy.min(0); hi=xy.max(0)
        mask=np.zeros(tuple((hi-lo+1)[::-1]),bool)
        mask[xy[:,1]-lo[1],xy[:,0]-lo[0]]=True
        idx=len(entities); masks[str(idx)]=mask
        entities.append(dict(node_id=idx,category=name,origin_xz=lo.tolist(),min_y=float(points[:,1].min()),max_y=float(points[:,1].max()),**extra))
    npz=folder/(scene+".npz"); tmp=folder/(scene+".tmp.npz")
    np.savez_compressed(tmp,**masks);tmp.replace(npz)
    record=dict(scene=scene,resolution=res,method=method,entities=entities,provenance=metadata,npz_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())
    p=folder/(scene+".json"); tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(record,allow_nan=False));tmp.replace(p)
    print(method,scene,len(entities),flush=True)
