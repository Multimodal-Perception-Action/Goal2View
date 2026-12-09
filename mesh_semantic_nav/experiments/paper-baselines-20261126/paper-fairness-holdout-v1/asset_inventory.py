"""Build component addresses from the pinned upstream Git LFS pointers."""
import json
import os
import re
import subprocess
from pathlib import Path
from prepare_assets import previous, assembled_index, available, OUT

idx=assembled_index()
jobs={}
def add(oid,size,repo,rev,rel,target):
    j=jobs.setdefault(oid,dict(oid=oid,size=size,repo=repo,rev=rev,rel=rel,paths=[]))
    assert j["size"]==size
    if str(target) not in j["paths"]:j["paths"].append(str(target))

tree={}
for line in previous.git("ls-tree","-r",previous.REV).decode().splitlines():
    desc,p=line.split("\t",1)
    tree[p]=desc.split()[2]
wanted={}
for s in json.loads((OUT/"holdout-frozen.json").read_bytes())["tasks"]:
    d=available(s)
    layout=json.loads((d/"native/scenes"/(s+".scene_instance.json")).read_bytes())
    templates={o["template_name"] for o in layout["object_instances"]}
    stems=templates|{x+"_collider" for x in templates}
    sel={p for p in tree if p.startswith("objects/") and Path(p).name.split(".")[0] in stems}
    sel|={f"stages/{s}.glb",f"stages/{s}.stage_config.json",f"semantics/scenes/{s}.semantic_config.json",
          "hssd-hab.scene_dataset_config.json","semantics/hssd-hab_semantic_lexicon.json"}
    for rel in sel:
        shared=(previous.E/"full-data-v1/scene_datasets/hssd-hab",previous.E/"pilot-data/scene_datasets/hssd-hab",previous.RELEASE/"habitat")
        if not any((base/rel).is_file() for base in shared):
            wanted.setdefault(rel,[]).append(d/"native"/rel)
    rel=f"scenes/{s}.glb"; item=idx[rel]
    add(item["lfs"]["oid"],item["size"],"hssd/hssd-scenes",previous.ASSEMBLY,rel,d/"source/assembled"/rel)

order=sorted(wanted)
cmd=["git","--git-dir="+str(previous.REPO),"cat-file","--batch"]
stream=subprocess.run(cmd,input=("".join(tree[p]+"\n" for p in order)).encode(),stdout=subprocess.PIPE,check=True).stdout
off=0
for rel in order:
    end=stream.index(b"\n",off)
    uid,typ,n=stream[off:end].split()
    assert uid.decode()==tree[rel] and typ==b"blob"
    body=stream[end+1:end+1+int(n)]
    off=end+int(n)+2
    if not body.startswith(b"version https://git-lfs.github.com/spec/v1"):continue
    digest=re.search(b"oid sha256:([0-9a-f]+)",body)[1].decode()
    size=int(re.search(b"size ([0-9]+)",body)[1])
    for dst in wanted[rel]:
        if not dst.is_file():add(digest,size,"hssd/hssd-hab",previous.REV,rel,dst)
assert off==len(stream)
(OUT/"download-components.json").write_text(json.dumps(sorted(jobs.values(),key=lambda j:(not j["rel"].startswith("scenes/"),-j["size"]))))
print("verified upstream manifest",len(jobs),sum(j["size"] for j in jobs.values()))

