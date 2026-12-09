"""Classify every official mesh reference before admission. Keep optional manipulation omissions visible."""
import io
import json
from pathlib import PurePosixPath
import subprocess
from full_materialize import BASE, put_json

def entries(tree,parts=()):
    if isinstance(tree,dict):
        for k,v in tree.items():
            if k in ("render_asset","collision_asset","mesh_filepath") and isinstance(v,str):
                yield parts+(k,),v
            else:yield from entries(v,parts+(k,))
    elif isinstance(tree,list):
        for i,v in enumerate(tree):yield from entries(v,parts+(i,))

def main():
    m=json.loads((BASE/"assets-manifest.json").read_bytes())
    paths={r["path"] for r in m["files"]}
    if (BASE/"supplemental-objects.json").is_file():
        paths.update(r["path"] for r in json.loads((BASE/"supplemental-objects.json").read_bytes()))
    cfgs=[r for r in m["files"] if r["path"].endswith(".object_config.json")]
    repo=BASE/"git-metadata.git"
    published=set(subprocess.check_output(["git",f"--git-dir={repo}","ls-tree","-r","--name-only",m["revision"]]).decode().splitlines())
    batched=subprocess.check_output(["git",f"--git-dir={repo}","cat-file","--batch"],
        input="".join(r["git_blob"]+"\n" for r in cfgs).encode())
    data=io.BytesIO(batched);gaps=[];critical=[]
    for r in cfgs:
        head=data.readline().split()
        assert head==[r["git_blob"].encode(),b"blob",str(r["bytes"]).encode()]
        raw=data.read(r["bytes"]);assert data.read(1)==b"\n"
        for keys,ref in entries(json.loads(raw)):
            target=str(PurePosixPath(r["path"]).parent/ref)
            if target in paths:continue
            row=dict(configuration=r["path"],key=list(keys),target=target)
            if (target not in published and len(keys)>=3 and keys[0]=="user_defined"
                and str(keys[1]).startswith("receptacle_mesh_") and keys[-1]=="mesh_filepath"
                and target.endswith(".filteredSupportSurface.glb")):
                gaps.append(row)
            else:critical.append(row)
    out=dict(revision=m["revision"],configurations=len(cfgs),critical=critical,
        unpublished_manipulation_receptacles=gaps)
    put_json(BASE/"original-config-audit.json",out)
    print(len(cfgs),"configurations",len(critical),"critical",len(gaps),"optional missing")
    if critical:raise SystemExit(1)

if __name__=="__main__":main()
