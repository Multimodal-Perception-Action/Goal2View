"""Install just the wheel closure of the inference stack from the author's hashed lock."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from urllib.parse import urlsplit
from urllib.request import Request,urlopen
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
import time

D=Path(__file__).resolve().parent
packages={r["name"]:r for r in tomllib.loads((D/"stopwatch-main/uv.lock").read_text())["package"]}
dest=Path(os.environ["W"])/"matched-stopwatch-wheels"
dest.mkdir(exist_ok=True)
closure={}
tag_rank = {tag: rank for rank,tag in enumerate(sys_tags())}
def add(name,extra=()):
    row=packages[name]
    if name not in closure:
        closure[name]=row
        for dep in row.get("dependencies",[]):
            add(dep["name"],dep.get("extra",[]))
    for x in extra:
        for dep in row.get("optional-dependencies",{})[x]:
            add(dep["name"],dep.get("extra",[]))
for n in ("torch","torchvision","transformers","pyyaml","pillow","accelerate"):
    add(n)

def fetch(row):
    matches=[]
    for w in row.get("wheels",[]):
        name=w["url"].split("/")[-1]
        tags = parse_wheel_filename(name)[3]
        ranks = [tag_rank[tag] for tag in tags if tag in tag_rank]
        if ranks:
            matches.append((min(ranks), name, w))
    if not matches:raise ValueError(("no compatible wheel",row["name"]))
    w=min(matches,key=lambda item:item[:2])[2]
    path=dest/w["url"].split("/")[-1]
    def good(p):
        if not p.exists() or p.stat().st_size!=w["size"]:return False
        with p.open("rb") as src:
            return hashlib.file_digest(src,"sha256").hexdigest()==w["hash"].split(":")[1]
    if good(path):return str(path)
    tmp=path.with_suffix(".part")
    for attempt in range(4):
        try:
            if w["size"]>24*1024*1024:
                from ranged import finish_ranges
                finish_ranges(w["url"],tmp,w["size"])
            size=tmp.stat().st_size if tmp.exists() else 0
            if size < w["size"]:
                req=Request(w["url"],headers={"Range":f"bytes={size}-"} if size else {})
                with urlopen(req,timeout=60) as src,tmp.open("ab" if size and src.status==206 else "wb") as out:
                    while chunk:=src.read(1048576):out.write(chunk)
            if not good(tmp):raise ValueError(str(tmp))
            tmp.replace(path)
            print("OK",row["name"],flush=True)
            return str(path)
        except (OSError,ValueError) as ex:
            print(str(ex),flush=True)
            if attempt==3:raise
            time.sleep(2**attempt)
print("wheel_count",len(closure),flush=True)
with ThreadPoolExecutor(max_workers=6) as ex:
    paths=list(ex.map(fetch,closure.values()))
venv=Path(os.environ["W"])/"matched-stopwatch-py312/bin/python"
subprocess.run([os.environ["PY"],"-m","pip","--python",str(venv),"install","--no-deps","--no-index",*paths],check=True)
subprocess.run([str(venv),"-c","import torch,torchvision,transformers;print(torch.__version__,torchvision.__version__,transformers.__version__,torch.cuda.get_device_name())"],check=True)

