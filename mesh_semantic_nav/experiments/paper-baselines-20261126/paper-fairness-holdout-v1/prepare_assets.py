"""Materialize the pinned public HSSD release for the prospectively selected buildings."""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import requests
from freeze import OUT,E

sys.path.insert(0,str(E/"visibility-endpoint-v1"))
import holdout as previous

def assembled_index():
    pinned=OUT/"assembly-pointers.json"
    if pinned.is_file():
        return json.loads(pinned.read_bytes())
    url=f"https://hf-mirror.com/api/datasets/hssd/hssd-scenes/tree/{previous.ASSEMBLY}/scenes"
    items={}
    while url:
        response=requests.get(url,timeout=(10,45))
        response.raise_for_status()
        items.update((r["path"],r) for r in response.json())
        url=response.links.get("next",{}).get("url")
    return items

def available(s):
    return Path(os.environ["W"])/"paper-fairness-holdout-v1-assets"/s

def verify_geometry_assets(native,selected,tree):
    inventory=set(tree)
    count=0
    for rel in selected:
        if not rel.endswith((".object_config.json",".stage_config.json")):continue
        spec=json.loads((native/rel).read_bytes())
        for k in ("render_asset","collision_asset"):
            value=spec.get(k)
            if not value:continue
            member=os.path.normpath(str(Path(rel).parent/value))
            if member not in inventory:raise FileNotFoundError((rel,k,member))
            previous.native(member,native)
            if not (native/member).is_file():raise FileNotFoundError(member)
            count+=1
    return count

def build(s,tree,index):
    p=available(s)
    native=p/"native"
    layout=f"scenes/{s}.scene_instance.json"
    previous.native(layout,native)
    config=json.loads((native/layout).read_bytes())
    assets={o["template_name"] for o in config["object_instances"]}
    prefix=set(assets)|{a+"_collider" for a in assets}
    selected=[f for f in tree if f.startswith("objects/") and Path(f).name.split(".")[0] in prefix]
    for folder,suffix in (("stages",".stage_config.json"),("stages",".glb"),("semantics/scenes",".semantic_config.json")):
        selected.append(f"{folder}/{s}{suffix}")
    selected+=["hssd-hab.scene_dataset_config.json","semantics/hssd-hab_semantic_lexicon.json"]
    selected=sorted(set(selected))
    print(s,len(selected),"native files",flush=True)
    src=p/"source"
    (src/"assembled/scenes").mkdir(parents=True,exist_ok=True)
    (src/"habitat").mkdir(exist_ok=True)
    for k,v in (("scenes",native/"scenes"),("semantics",previous.RELEASE/"habitat/semantics")):
        dest=src/"habitat"/k
        if not dest.is_symlink():dest.symlink_to(v)
    n=f"scenes/{s}.glb"; item=index[n]; dest=src/"assembled"/n
    with cf.ThreadPoolExecutor(5) as q:
        assembly=q.submit(previous.fetch,"hssd/hssd-scenes",previous.ASSEMBLY,n,dest,item["lfs"]["oid"],item["size"])
        list(q.map(lambda f:previous.native(f,native),selected))
        assembly.result()
    reference_count=verify_geometry_assets(native,selected,tree)
    sys.path.insert(0,str(E/"dual_map"))
    from build_semantics_v2 import extract
    extract(src,s,OUT/"maps")
    stats=dict(scene=s,native_files=len(selected),assembled_sha256=item["lfs"]["oid"],assembled_bytes=item["size"],
               native_revision=previous.REV,assembly_revision=previous.ASSEMBLY,collision_and_render_references=reference_count)
    durable=OUT/"assets"/s
    durable.mkdir(parents=True,exist_ok=True)
    stats["asset_root"]=str(p)
    (durable/"ready.json").write_text(json.dumps(stats,indent=2))
    print("READY",s,flush=True)

if __name__=="__main__":
    import fcntl
    lock=(OUT/"asset.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    chosen=json.loads((OUT/"holdout-frozen.json").read_bytes())["tasks"]
    names=previous.git("ls-tree","-r","--name-only",previous.REV).decode().splitlines()
    for attempt in range(4):
        try:
            idx=assembled_index()
            break
        except (requests.RequestException,ValueError):
            if attempt==3:raise
            time.sleep(2**attempt)
    with cf.ThreadPoolExecutor(3) as q:
        futures=[q.submit(build,s,names,idx) for s in chosen if not (OUT/"assets"/s/"ready.json").is_file()]
        for future in cf.as_completed(futures):future.result()

