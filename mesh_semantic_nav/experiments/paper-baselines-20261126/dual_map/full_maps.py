"""Build the six-category map for every unique published validation scene, without opening goals."""
import argparse
import collections
import json
from pathlib import Path
import shutil
import tempfile
import traceback

import cv2
import numpy as np

from build_semantics_v2 import extract


def audit(release, scene, folder):
    import csv
    with (release / "habitat/semantics/objects.csv").open(encoding="utf8") as source:
        catalogue = {r["id"]: r["main_category"] for r in csv.DictReader(source)}
    from build_semantics import CATEGORIES
    layout = json.loads((release / "habitat/scenes" / (scene+".scene_instance.json")).read_bytes())
    expected = collections.Counter(catalogue.get(r["template_name"]) for r in layout["object_instances"]
                                   if catalogue.get(r["template_name"]) in CATEGORIES)
    doc = json.loads((folder / (scene+".json")).read_bytes())
    rows = doc["entities"]
    assert doc["scene"] == scene and collections.Counter(r["category"] for r in rows) == expected
    assert len({(r["template"], r["placement"]) for r in rows}) == len(rows)
    with np.load(folder / (scene+".npz"), allow_pickle=False) as arrays:
        assert set(arrays.files) == {str(r["node_id"]) for r in rows}
        for key in arrays.files:
            assert arrays[key].dtype == bool and arrays[key].ndim == 2 and arrays[key].any()
    return dict(counts=dict(expected), entities=len(rows), max_alignment_m=max((r["alignment_m"] for r in rows),default=0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("hssd",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--scenes",type=Path,required=True)
    p.add_argument("--reuse",type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    scenes = sorted({json.loads(x)["scene"] for x in args.scenes.read_text().splitlines()})
    assert len(scenes) == 42
    result = {"expected":len(scenes),"verified":{},"errors":{}}
    for scene in scenes:
        try:
            if not all((args.out/(scene+ext)).is_file() for ext in (".json",".npz")):
                with tempfile.TemporaryDirectory(dir=args.out) as scratch:
                    tmp = Path(scratch)
                    if args.reuse and all((args.reuse/(scene+ext)).is_file() for ext in (".json",".npz")):
                        for ext in (".json",".npz"):
                            shutil.copy2(args.reuse/(scene+ext), tmp/(scene+ext))
                    else:
                        extract(args.hssd,scene,tmp)
                    audit(args.hssd,scene,tmp)
                    for ext in (".npz",".json"):
                        (tmp/(scene+ext)).replace(args.out/(scene+ext))
            result["verified"][scene]=audit(args.hssd,scene,args.out)
        except Exception as error:
            result["errors"][scene]=repr(error)
            traceback.print_exc()
        summary=args.out/"map-audit.json"
        tmp=summary.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2))
        tmp.replace(summary)
    print(len(result["verified"]),"verified", result["errors"],flush=True)
    if result["errors"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
