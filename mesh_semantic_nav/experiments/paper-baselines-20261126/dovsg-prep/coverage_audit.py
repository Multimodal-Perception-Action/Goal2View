"""After all frozen pilot predictions, measure independent multi-view coverage."""
from collections import Counter
import csv
import json
import os
import pickle
import struct
from pathlib import Path

import numpy as np

HERE = Path(os.environ["DOVSG_E"])
DATA = Path("/storage/users/lijingxuan/mesh-semantic-nav/datasets/navigation-benchmarks-20261125/hssd")


def main():
    freeze=json.loads((HERE.parent/"frozen/freeze.json").read_bytes())
    source=HERE/"hssd-nav-v1"
    if not (source/"summary.json").is_file():
        raise ValueError("Refuse scorer truth until pilot navigation has finished")
    with (DATA/"habitat/semantics/objects.csv").open() as f:
        cat={r["id"]:r["main_category"] for r in csv.DictReader(f)}
    report={}
    for scene in freeze["smoke_scenes"]:
        with (DATA/"assembled/scenes"/(scene+".glb")).open("rb") as f:
            magic, version, _, size, chunk=struct.unpack("<4sIII4s",f.read(20))
            assert (magic,version,chunk)==(b"glTF",2,b"JSON")
            nodes=json.loads(f.read(size))["nodes"]
        by_node={i:cat.get(n["extras"]["fp_asset"],"unknown") for i,n in enumerate(nodes) if "fp_asset" in n.get("extras",{})}
        obs=HERE.parent/"clio-batch/hssd-frames-v1"/scene
        manifest=json.loads((obs/"manifest.json").read_bytes())
        visible, material, matched=Counter(),Counter(),Counter()
        for i, frame in enumerate(manifest["frames"]):
            with np.load(obs/frame["file"]) as z:
                truth=z["instance"]
            path=source/"scenes"/scene/"native/step_0/semantic_memory"/(f"{i:06d}.pkl")
            with path.open("rb") as f:
                masks=pickle.load(f)["mask"]
            if masks is None:
                masks=()
            for k, n in zip(*np.unique(truth,return_counts=True)):
                if k not in by_node or by_node[k] not in freeze["categories"]:
                    continue
                visible[k]+=1
                if n>=16:material[k]+=1
                target=truth==k
                if any(np.count_nonzero(m&target)/np.count_nonzero(m|target)>=.5 for m in masks):
                    matched[k]+=1
        report[scene]={c:dict(source_instances=sum(v==c for v in by_node.values()),
            visible_one_or_more=sum(by_node[k]==c for k in visible),
            visible_three_views=sum(by_node[k]==c and n>=3 for k,n in visible.items()),
            at_least_16_pixels_in_three_views=sum(by_node[k]==c and n>=3 for k,n in material.items()),
            predicted_mask_iou_ge_05_in_three_views=sum(by_node[k]==c and n>=3 for k,n in matched.items()))
            for c in freeze["categories"]}
    (source/"posthoc-view-coverage.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
