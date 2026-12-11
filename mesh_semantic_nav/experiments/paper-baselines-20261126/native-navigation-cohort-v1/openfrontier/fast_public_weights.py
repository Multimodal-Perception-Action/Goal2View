"""Resume the one public InternVL shard using validated byte ranges; verify against official SHA-256."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from pathlib import Path
import os, json, hashlib, time, shutil
W=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
src=W/"OpenFrontier-main/OpenGVLab/InternVL3-2B"
folder=W/"src/internvl-public-chunks"
folder.mkdir(exist_ok=True)
manifest=json.loads(Path(__file__).with_name("internvl-public-manifest.json").read_bytes())
assert manifest["modelId"]=="OpenGVLab/InternVL3-2B"
row=next(item for item in manifest["siblings"] if item["rfilename"]=="model.safetensors")
total=row["size"]
digest=row["lfs"]["sha256"]
rev=manifest["sha"]
srcpart=src/"model.safetensors.part"
dest=src/"model.safetensors"
# Capture a stable completed prefix of the earlier sequential stream.
bounds=folder/"bounds.json"
if not bounds.is_file():
    base=(srcpart.stat().st_size//(1024*1024))*(1024*1024) if srcpart.is_file() else 0
    bounds.write_text(json.dumps({"start":base,"size":total,"sha256":digest,"step":8*1024*1024}))
layout=json.loads(bounds.read_text())
base,step=layout["start"],layout["step"]
assert layout["sha256"]==digest and layout["size"]==total
urls=[f"https://modelscope.cn/models/OpenGVLab/InternVL3-2B/resolve/master/model.safetensors",
      f"https://hf-mirror.com/OpenGVLab/InternVL3-2B/resolve/{rev}/model.safetensors"]
def fetch(start):
    end=min(start+step,total)-1
    target=folder/str(start)
    if target.is_file() and target.stat().st_size==end-start+1:
        return target
    tmp=folder/(str(start)+".part")
    for trial in range(6):
        try:
            url=urls[trial%len(urls)]+f"?of_range={start}"
            q=Request(url,headers={"Range":f"bytes={start}-{end}","User-Agent":"OpenFrontier-public-weight-setup/1.0"})
            with urlopen(q,timeout=35) as resp:
                if resp.status!=206 or resp.headers.get("Content-Range")!=f"bytes {start}-{end}/{total}":
                    raise ValueError("Invalid HTTP range")
                with tmp.open("wb") as out:
                    while data:=resp.read(1024*1024): out.write(data)
            if tmp.stat().st_size!=end-start+1: raise ValueError("Incomplete response")
            tmp.replace(target)
            return target
        except Exception as err:
            if trial==5: raise RuntimeError(str(start)) from err
            time.sleep(1+trial)
ranges=list(range(base,total,step))
with ThreadPoolExecutor(max_workers=8) as pool:
    futures=[pool.submit(fetch,i) for i in ranges]
    for n,done in enumerate(as_completed(futures),1):
        done.result()
        if n%20==0 or n==len(futures): print("verified-range",n,"of",len(futures),flush=True)
tmp=src/"model.safetensors.verified-assembly"
h=hashlib.sha256()
with tmp.open("wb") as out:
    if base:
        with srcpart.open("rb") as prefix:
            left=base
            while left:
                data=prefix.read(min(left,1024*1024))
                if not data: raise RuntimeError("Incomplete base prefix")
                h.update(data);out.write(data);left-=len(data)
    for i in ranges:
        with (folder/str(i)).open("rb") as f:
            while data:=f.read(1024*1024): h.update(data);out.write(data)
assert h.hexdigest()==digest and tmp.stat().st_size==total
os.replace(tmp,dest)
print("verified-shard",total,digest,flush=True)
