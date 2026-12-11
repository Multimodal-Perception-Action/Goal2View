"""Assemble the original SAM2 runtime files with Git blob hashes, excluding demo assets."""
import concurrent.futures
import hashlib
import io
import json
import tarfile
from pathlib import Path
import time
import requests

root=Path(__file__).resolve().parent
commit="7e1596c0b6462eb1d1ba7e1492430fed95023598"
repo="facebookresearch/segment-anything-2"

def get(url):
    for i in range(4):
        try:
            r=requests.get(url,timeout=(8,25));r.raise_for_status();return r.content
        except requests.RequestException:
            if i==3:raise
            time.sleep(1+i)

def download(item):
    name=item["path"]
    blob=get(f"https://raw.githubusercontent.com/{repo}/{commit}/{name}")
    digest=hashlib.sha1(b"blob "+str(len(blob)).encode()+b"\0"+blob).hexdigest()
    if digest!=item["sha"]:raise ValueError(name)
    return name,blob

items=json.loads(get(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"))["tree"]
files=[r for r in items if r["type"]=="blob" and (r["path"].startswith(("sam2/","sam2_configs/")) or r["path"] in ("LICENSE","setup.py","pyproject.toml"))]
assert len(files)>10
with tarfile.open(root/"sam2-pinned-runtime.tgz","w:gz") as archive:
    def add(name,blob):
        info=tarfile.TarInfo(name);info.size=len(blob);archive.addfile(info,io.BytesIO(blob))
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        for name,blob in pool.map(download,files):add(name,blob)
    add(".source-files.json",json.dumps({r["path"]:r["sha"] for r in files},indent=2).encode())
    add(".source-commit",commit.encode())
print(commit,len(files),"verified upstream files")
