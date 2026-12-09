"""Fetch the upstream SAM3 source tree at the OpenFrontier submodule revision."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen, Request
import hashlib, json, time

here=Path(__file__).resolve().parent
src=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier/OpenFrontier-main/third_party/sam3")
rev="5dd401d1c5c1d5c3eedff06d41b77af824517619"
tree=json.loads((here/"sam3-tree.json").read_bytes())
assert tree["sha"]==rev and not tree["truncated"]
rows=[x for x in tree["tree"] if x["type"]=="blob" and (x["path"].startswith("sam3/") or x["path"] in ["pyproject.toml","LICENSE","README.md"])]
def get(r):
    name=r["path"]
    dst=src/name
    def ok(blob):
        return len(blob)==r["size"] and hashlib.sha1(b"blob "+str(len(blob)).encode()+bytes([0])+blob).hexdigest()==r["sha"]
    if dst.is_file() and ok(dst.read_bytes()): return
    urls=[f"https://raw.githubusercontent.com/facebookresearch/sam3/{rev}/{name}",
          f"https://cdn.jsdelivr.net/gh/facebookresearch/sam3@{rev}/{name}"]
    last=None
    for url in urls*2:
        try:
            with urlopen(Request(url,headers={"User-Agent":"OpenFrontier-source-setup"}),timeout=20) as f:
                blob=f.read()
            if not ok(blob): raise ValueError("Integrity: "+name)
            dst.parent.mkdir(exist_ok=True,parents=True)
            tmp=dst.with_suffix(dst.suffix+".transfer")
            tmp.write_bytes(blob)
            tmp.replace(dst)
            return
        except Exception as err:
            last=err
    raise RuntimeError(name) from last
with ThreadPoolExecutor(max_workers=8) as workers:
    list(workers.map(get,rows))
print(rev,"verified",len(rows),"files",sum(r["size"] for r in rows),"bytes",flush=True)
