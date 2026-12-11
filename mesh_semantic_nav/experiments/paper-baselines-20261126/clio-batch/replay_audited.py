"""Execute the pinned shared replay on Clio maps and an isolated audit directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPSTREAM = ROOT / "official-run"
sys.path.insert(0, str(UPSTREAM))


def same_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temp = target.with_suffix(target.suffix + ".copying")
        shutil.copyfile(source,temp)
        temp.replace(target)
    if source.read_bytes() != target.read_bytes():
        raise ValueError("Frozen file contents changed: " + str(target))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("scene")
    p.add_argument("stage",choices=["finite","undefined"])
    args=p.parse_args()
    pins={"paired_eval.py":"465f1151d2790ddbe2fca5e073aa75d623b11e2e4b145070d53bfacbfbb51091",
          "finish_valid.py":"aa7c30ed952e41c424438aa85a10b21172f1872aa6c1582bcdc3205befbbf025",
          "undefined_episodes.py":"b899936276c72b21144dfe82df1f1b742f507948ec50c8cb18d621c6b45a561a"}
    for name,digest in pins.items():
        if hashlib.sha256((UPSTREAM/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Recheck shared scoring code that changed: "+name)
    from scene_scope import scoped_assets
    os.environ["E"]=str(ROOT)
    assets=scoped_assets(args.scene)
    audit=HERE/"hssd-audit-v1"
    scope=audit/"official-run/input-audit"/args.scene
    rows_path=UPSTREAM/"input-audit"/args.scene/"benchmark-static.json"
    rows=json.loads(rows_path.read_bytes())
    same_copy(rows_path,scope/"benchmark-static.json")
    for name in ("smoke-ids.txt","freeze.json"):
        same_copy(ROOT/"frozen"/name,audit/"frozen"/name)
    precomputed=HERE/"hssd-graph-v1/semantic_maps"
    maps=audit/"dual_map/full_semantic_maps_v1"
    for suffix in (".json",".npz"):
        name=args.scene+suffix
        same_copy(precomputed/name,maps/name)
    # Preserve validated ordinary finite records. finish_valid skips each existing
    # episode; all newly written outputs live under the independent audit root.
    originals=HERE/"hssd-nav-v1/official-run/paired-v1/full/dual"/args.scene
    replays=audit/"official-run/paired-v1/full/dual"/args.scene
    for row in rows:
        if row["runtime"] is None or row["runtime"]<=0:
            continue
        file=originals/(row["id"]+".json")
        if file.is_file() and not (replays/file.name).exists():
            same_copy(file,replays/file.name)
    os.environ["E"]=str(audit)
    if args.stage=="finite":
        import finish_valid
        sys.argv=[str(UPSTREAM/"finish_valid.py"),"--scene",args.scene,"--method","dual",
                  "--split","full","--assets",str(assets),"--maps",str(maps)]
        finish_valid.main()
    else:
        import undefined_episodes
        def resolve(scene):
            if scene!=args.scene:
                raise ValueError(scene)
            return assets
        undefined_episodes.scoped_assets=resolve
        sys.argv=[str(UPSTREAM/"undefined_episodes.py"),args.scene,"--method","dual","--gpu","1"]
        undefined_episodes.main()


if __name__=="__main__":
    main()
