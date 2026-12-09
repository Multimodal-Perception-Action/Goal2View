"""Resolve the original HSSD object files for all ObjectNav val scenes at a pinned revision."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
import urllib.request

REPO="hssd/hssd-hab"
REV="4369cb9876214c7fbebcf552eb532380e4d287e4"

def listing(group, cache):
    dest = cache/(group.replace("/","-")+".json")
    if dest.is_file():
        return json.loads(dest.read_bytes())
    url=f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{group}?limit=1000&recursive=true"
    rows=[]
    while url:
        for attempt in range(6):
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"HSSD-evaluation-asset-index/1"})
                with urllib.request.urlopen(req,timeout=40) as resp:
                    rows.extend(x for x in json.load(resp) if x["type"]=="file")
                    m=re.search(r'<([^>]+)>;\s*rel="next"',resp.headers.get("Link",""))
                    url=m.group(1) if m else None
                break
            except OSError:
                if attempt==5: raise
                time.sleep(min(2**(attempt+1),40))
    dest.with_suffix(".tmp").write_text(json.dumps(rows,separators=(",",":")))
    dest.with_suffix(".tmp").replace(dest)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("habitat",type=Path);p.add_argument("frozen",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cache=args.out/("tree-"+REV);cache.mkdir(exist_ok=True)
    scenes=sorted({json.loads(line)["scene"] for line in args.frozen.read_text().splitlines()})
    assert len(scenes)==42
    scene_templates={}
    templates=set()
    for scene in scenes:
        layout=json.loads((args.habitat/"scenes"/(scene+".scene_instance.json")).read_bytes())
        if layout.get("articulated_object_instances"): raise ValueError((scene,"unexpected articulated objects"))
        names=sorted({obj["template_name"] for obj in layout["object_instances"]})
        scene_templates[scene]=names;templates.update(names)
    groups=sorted({"objects/"+t[0] for t in templates}|{"objects/decomposed","objects/openings"})
    asset_files=defaultdict(list)
    alternate_colliders=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for rows in pool.map(lambda group:listing(group,cache),groups):
            for r in rows:
                template=Path(r["path"]).name.partition(".")[0]
                if template in templates:
                    asset_files[template].append(dict(path=r["path"],bytes=r["size"],
                        git_blob=r["oid"],lfs_sha256=r.get("lfs",{}).get("oid")))
                elif template.endswith("_collider") and template[:-len("_collider")] in templates:
                    alternate_colliders.append(dict(owner=template[:-len("_collider")],path=r["path"],bytes=r["size"],
                        git_blob=r["oid"],lfs_sha256=r.get("lfs",{}).get("oid")))
    missing=[]
    for name in sorted(templates):
        files={Path(r["path"]).name for r in asset_files[name]}
        if not {name+".object_config.json",name+".glb"}<=files:missing.append(name)
    rows=sorted((row for files in asset_files.values() for row in files),key=lambda r:r["path"])
    if len(rows)!=len({r["path"] for r in rows}):raise ValueError("duplicate file paths")
    manifest=dict(dataset=REPO,revision=REV,scene_ids=scenes,templates=len(templates),
        scene_templates=scene_templates,incomplete_templates=missing,file_count=len(rows),
        bytes=sum(r["bytes"] for r in rows),files=rows)
    dest=args.out/("unresolved-inventory.json" if missing else "assets-manifest.json")
    text=json.dumps(manifest,sort_keys=True,separators=(",",":"))
    if dest.exists() and dest.read_text()!=text:raise ValueError("frozen manifest changed")
    if not dest.exists():dest.write_text(text)
    supplemental=args.out/"supplemental-objects.json"
    encoded=json.dumps(sorted(alternate_colliders,key=lambda r:r["path"]),sort_keys=True,indent=2)
    if supplemental.exists() and supplemental.read_text()!=encoded:raise ValueError("frozen supplemental files changed")
    if not supplemental.exists():supplemental.write_text(encoded)
    print({k:v for k,v in manifest.items() if k not in ("scene_templates","scene_ids","files")},flush=True)
    if missing:raise SystemExit(1)

if __name__=="__main__":main()
