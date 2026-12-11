"""Freeze a disjoint sample without consulting any past or new navigation scores."""
import gzip
import hashlib
import json
import os
import zipfile
from pathlib import Path

OUT=Path(__file__).resolve().parent
E=OUT.parent
pack=Path(os.environ["RELEASE"])/"hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip"
salt="whole-mesh-independent-buildings-20261127-v1"
def rank(key): return hashlib.sha256((salt+"/"+key).encode()).hexdigest()
def base(scene): return scene.split("_")[0]
def freeze():
    val=json.loads((E/"known-mesh-external-v1/freeze-hssd.json").read_bytes())["full"]
    used=set(val)|set(json.loads((E/"visibility-endpoint-v1/blind/tasks.json").read_bytes()))
    with zipfile.ZipFile(pack) as z:
        train={Path(n).name.split(".")[0] for n in z.namelist() if n.startswith("train/content/") and n.endswith(".json.gz")}
        excluded={base(s) for s in used}
        selected=[]
        for s in sorted(train,key=rank):
            if base(s) in excluded:continue
            selected.append(s); excluded.add(base(s))
            if len(selected)==3:break
        assert len(selected)==3
        out={}; hashes={}; metadata=[]
        for s in selected:
            gz=z.read("train/content/"+s+".json.gz"); hashes[s]=hashlib.sha256(gz).hexdigest()
            eps=json.loads(gzip.decompress(gz))["episodes"]
            by={}
            for ep in eps:by.setdefault(ep["object_category"],[]).append(ep)
            out[s]=[]
            for cat,group in sorted(by.items()):
                for ep in sorted(group,key=lambda ep:rank(s+"/"+str(ep["episode_id"])))[:4]:
                    i=str(ep["episode_id"]);out[s].append(i)
                    metadata.append(dict(scene=s,id=i,category=cat,start=ep["start_position"],rotation=ep["start_rotation"]))
    manifest=dict(protocol="HSSD official training-split tasks held out from this project, not official validation",
                  salt=salt,excluded_scene_ids=sorted(used),base_id_before_underscore_excluded=True,
                  selection="first 3 distinct building prefixes by hashed id; first 4 tasks per available category by hashed id",
                  tasks=out,episode_files_sha256=hashes,entries=metadata)
    f=OUT/"holdout-frozen.json"; raw=json.dumps(manifest,sort_keys=True,indent=2)
    if f.is_file():assert f.read_text()==raw
    else:
        with f.open("x") as h:h.write(raw)
    print(f,hashlib.sha256(raw.encode()).hexdigest(),[(s,len(q)) for s,q in out.items()],flush=True)
if __name__=="__main__":freeze()

