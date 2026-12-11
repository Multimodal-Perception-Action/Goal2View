"""Extract a pinned native scene from a historical HSSD Git/LFS release for scorer diagnostics."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
from full_transfer import resolve,session


def main():
    p=argparse.ArgumentParser();p.add_argument("repo",type=Path);p.add_argument("revision");p.add_argument("scene");p.add_argument("output",type=Path)
    p.add_argument("--against",type=Path,help="Known native LFS SHA256 by path. Export a digest-checked differential tar.")
    a=p.parse_args()
    root=a.output/"source";root.mkdir(parents=True,exist_ok=True)
    def git(*args,data=None):return subprocess.check_output(["git","--git-dir="+str(a.repo),*args],input=data)
    assert git("rev-parse",a.revision).decode().strip()==a.revision
    entries={r.split("\t")[1]:r.split("\t")[0].split()[-1] for r in git("ls-tree","-r",a.revision).decode().splitlines()}
    def blob(path):return git("cat-file","blob",entries[path])
    layout="scenes/"+a.scene+".scene_instance.json"
    names={o["template_name"] for o in json.loads(blob(layout))["object_instances"]}
    paths={layout,"hssd-hab.scene_dataset_config.json","semantics/hssd-hab_semantic_lexicon.json",
            "stages/"+a.scene+".glb","stages/"+a.scene+".stage_config.json"}
    for path in entries:
        if path.startswith("objects/") and Path(path).name.partition(".")[0] in names:paths.add(path)
    def referenced(tree):
        if isinstance(tree,dict):
            for k,v in tree.items():
                if k in ("render_asset","collision_asset","mesh_filepath") and isinstance(v,str):yield k,v
                else:yield from referenced(v)
        elif isinstance(tree,list):
            for v in tree:yield from referenced(v)
    for path in sorted(paths):
        if path.endswith("object_config.json"):
            for key,ref in referenced(json.loads(blob(path))):
                rel=(Path(path).parent/ref).as_posix()
                if rel in entries:paths.add(rel)
                elif key!="mesh_filepath":raise ValueError(("missing old release object dependency",path,ref))
    ids=sorted(paths)
    contents=io.BytesIO(git("cat-file","--batch",data="".join(entries[path]+"\n" for path in ids).encode()))
    lfs={}; rows=[]
    for path in ids:
        oid,kind,size=contents.readline().split()
        assert oid.decode()==entries[path] and kind==b"blob"
        data=contents.read(int(size));assert contents.read(1)==b"\n"
        target=root/path;target.parent.mkdir(exist_ok=True,parents=True)
        if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
            sha=data.splitlines()[1].split(b":")[-1].decode();n=int(data.splitlines()[2].split()[-1]);lfs[path]=(sha,n)
        else:
            target.write_bytes(data);sha=hashlib.sha256(data).hexdigest();n=len(data)
        rows.append(dict(path=path,git_blob=entries[path],sha256=sha,bytes=n))
    existing=json.loads(a.against.read_bytes()) if a.against else {}
    missing=[(path,h,n) for path,(h,n) in lfs.items() if existing.get(path)!=h and (not (root/path).is_file() or hashlib.sha256((root/path).read_bytes()).hexdigest()!=h)]
    batches=sorted({(h,n) for _,h,n in missing})
    links={key:url for j in range(0,len(batches),96) for key,url in resolve(batches[j:j+96]).items()}
    def download(t):
        path,h,n=t
        for attempt in range(4):
            try:
                resp=session().get(links[h],timeout=(10,60));resp.raise_for_status();data=resp.content
                assert len(data)==n and hashlib.sha256(data).hexdigest()==h
                (root/path).write_bytes(data);return
            except Exception:
                if attempt==3:raise RuntimeError(("unable to verify",path)) from None
                time.sleep(2+attempt)
    with ThreadPoolExecutor(max_workers=10) as pool:list(pool.map(download,missing))
    manifest=dict(scene=a.scene,revision=a.revision,templates=len(names),files=rows)
    (a.output/"manifest.json").write_text(json.dumps(manifest,separators=(",",":")))
    tarpath=a.output/("source-verified.tar" if not a.against else "changed-vs-current.tar")
    with tarfile.open(tarpath,"w") as tar:
        for r in rows:
            if existing.get(r["path"])!=r["sha256"]:tar.add(root/r["path"],arcname=r["path"])
    print(a.scene,len(names),len(rows),sum(i["bytes"] for i in rows),tarpath,flush=True)

if __name__=="__main__":main()
