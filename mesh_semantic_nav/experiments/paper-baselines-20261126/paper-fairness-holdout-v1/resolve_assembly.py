"""Resolve three public Git LFS pointers at the release revision before download."""
from pathlib import Path
import json
import requests
root=Path(__file__).resolve().parent
wanted={"scenes/"+s+".glb" for s in json.loads((root/"holdout-frozen.json").read_bytes())["tasks"]}
url="https://huggingface.co/api/datasets/hssd/hssd-scenes/tree/05778c2a54a97a827e13b662e48fa6a509d7af00/scenes"
rows={}
while url and set(rows)!=wanted:
    reply=requests.get(url,timeout=(8,30))
    reply.raise_for_status()
    rows.update((i["path"],i) for i in reply.json() if i["path"] in wanted)
    url=reply.links.get("next",{}).get("url")
assert set(rows)==wanted and all(len(i["lfs"]["oid"])==64 and i["lfs"]["size"]==i["size"] for i in rows.values())
(root/"assembly-pointers.json").write_text(json.dumps(rows,sort_keys=True))
print([(k,i["size"]) for k,i in rows.items()])

