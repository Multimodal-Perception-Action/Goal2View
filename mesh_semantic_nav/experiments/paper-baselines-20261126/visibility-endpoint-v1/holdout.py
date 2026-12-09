"""Materialize two independently hash-selected HSSD scenes with original train episodes."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import gzip
import requests

OUT=Path(__file__).resolve().parent
E=OUT.parent
RELEASE=Path(os.environ["RELEASE"])/"hssd"
REV="4369cb9876214c7fbebcf552eb532380e4d287e4"
ASSEMBLY="05778c2a54a97a827e13b662e48fa6a509d7af00"
REPO=E/"full-data-v1/git-metadata.git"
BLIND=OUT/"blind"
def rank(s):return hashlib.sha256(("visibility-blind-1/"+s).encode()).hexdigest()
def git(*args):return subprocess.check_output(["git","--git-dir="+str(REPO),*args])
def fetch(repo,rev,name,target,digest,size):
    if target.is_file() and target.stat().st_size==size and hashlib.sha256(target.read_bytes()).hexdigest()==digest:return
    tmp=target.with_suffix(target.suffix+".part")
    for attempt in range(4):
        try:
            url=f"https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{name}"
            with requests.get(url,stream=True,timeout=(10,50),params={"download":"true","v":str(int(time.time()))}) as reply:
                reply.raise_for_status()
                sha=hashlib.sha256()
                with tmp.open("wb") as f:
                    for block in reply.iter_content(1<<20):f.write(block);sha.update(block)
            if tmp.stat().st_size!=size or sha.hexdigest()!=digest:raise IOError("unexpected bytes for "+name)
            tmp.replace(target);return
        except Exception as e:
            if attempt==3:raise RuntimeError("unable to materialize "+name+" ("+type(e).__name__+")") from None
            time.sleep(2**attempt)

def native(f,folder):
    target=folder/f
    if target.is_file():return
    target.parent.mkdir(exist_ok=True,parents=True)
    for loc in [E/"full-data-v1/scene_datasets/hssd-hab",E/"pilot-data/scene_datasets/hssd-hab",RELEASE/"habitat"]:
        if (loc/f).is_file():
            target.symlink_to((loc/f).resolve());return
    content=git("show",REV+":"+f)
    if content.startswith(b"version https://git-lfs.github.com/spec/v1"):
        lines=content.decode().splitlines()
        fetch("hssd/hssd-hab",REV,f,target,lines[1].split(":")[-1],int(lines[2].split()[-1]))
    else:
        tmp=target.with_suffix(target.suffix+".part"); tmp.write_bytes(content);tmp.replace(target)

def main():
    BLIND.mkdir(exist_ok=True)
    with zipfile.ZipFile(RELEASE/"objectnav/objectnav_hssd-hab_v0.2.5.zip") as z:
        val={Path(n).name.split(".")[0] for n in z.namelist() if n.startswith("val/content/") and n.endswith(".gz")}
        pool={Path(n).name.split(".")[0] for n in z.namelist() if n.startswith("train/content/") and n.endswith(".gz")}-val
        scenes=sorted(pool,key=rank)[:2]
        manifest={}
        for scene in scenes:
            obj=json.loads(gzip.decompress(z.read("train/content/"+scene+".json.gz")))
            cats=sorted({ep["object_category"] for ep in obj["episodes"]})
            manifest[scene]=[str(ep["episode_id"]) for c in cats for ep in sorted((e for e in obj["episodes"] if e["object_category"]==c),key=lambda e:rank(scene+"/"+str(e["episode_id"])))[:2]]
    frozen=BLIND/"tasks.json"
    value=json.dumps(manifest,sort_keys=True,indent=2)
    if frozen.exists():assert frozen.read_text()==value
    else:frozen.write_text(value)
    print("Frozen",[(s,len(a)) for s,a in manifest.items()],flush=True)
    entries=git("ls-tree","-r","--name-only",REV).decode().splitlines()
    def get_scene(scene):
        scratch=Path(os.environ["W"])/"visibility-endpoint-v1-blind"/scene
        folder=scratch/"native"
        scenejson="scenes/"+scene+".scene_instance.json"
        native(scenejson,folder)
        layout=json.loads((folder/scenejson).read_bytes())
        names={o["template_name"] for o in layout["object_instances"]}
        selected=[s for s in entries if s.startswith("objects/") and Path(s).name.split(".")[0] in (names|{n+"_collider" for n in names})]
        selected+=["stages/"+scene+".stage_config.json","stages/"+scene+".glb","hssd-hab.scene_dataset_config.json",
                   "semantics/hssd-hab_semantic_lexicon.json","semantics/scenes/"+scene+".semantic_config.json"]
        with cf.ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(lambda f:native(f,folder),selected))
        p=scratch/"source"
        for sub in ("habitat","assembled/scenes"):(p/sub).mkdir(parents=True,exist_ok=True)
        for obj in ("scenes","semantics"):
            link=p/"habitat"/obj
            if not link.exists():link.symlink_to((folder/obj if obj=="scenes" else RELEASE/"habitat/semantics").resolve())
        repo="hssd/hssd-scenes"; name="scenes/"+scene+".glb"
        url=f"https://hf-mirror.com/api/datasets/{repo}/tree/{ASSEMBLY}/scenes"
        while url:
            resp=requests.get(url,timeout=40);resp.raise_for_status()
            item=next((x for x in resp.json() if x["path"]==name),None)
            if item:break
            url=resp.links.get("next",{}).get("url")
        if not item:raise ValueError(name)
        fetch(repo,ASSEMBLY,name,p/"assembled"/name,item["lfs"]["oid"],item["size"])
        sys.path.insert(0,str(E/"dual_map"))
        from build_semantics_v2 import extract
        extract(p,scene,BLIND/"maps")
        print("READY",scene,flush=True)
    with cf.ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(get_scene,scenes))
if __name__=="__main__":main()
