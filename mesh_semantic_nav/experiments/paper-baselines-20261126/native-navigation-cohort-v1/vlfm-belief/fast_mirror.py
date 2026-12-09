"""Use mirror byte ranges; validate the entire object against Google's own GCS digest."""
from concurrent.futures import ThreadPoolExecutor
import base64
import hashlib
import re
import sys
from pathlib import Path
import requests

name=sys.argv[1]
W=Path(sys.argv[2])
base="https://hf-mirror.com/utnah/clip/resolve/main/"+name
head=requests.head("https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/"+name,timeout=20)
head.raise_for_status()
total=int(head.headers["content-length"])
md5=head.headers["x-goog-hash"].split("md5=")[-1]
chunk=8<<20
N=(total+chunk-1)//chunk
folder=W/(name+".mirror-parts")
folder.mkdir(exist_ok=True)
def run(i):
 a,b=chunk*i,min(chunk*(i+1),total)-1
 part=folder/str(i)
 for retry in range(3):
    if (W/name).is_file(): return
    done=part.stat().st_size if part.exists() else 0
    if done==b-a+1:return
    assert done<b-a+1
    try:
      # A separate resolve request signs the requested range for HF Xet origins.
      with requests.get(base,params={"download":"true","part":i},headers={"Range":f"bytes={a+done}-{b}"},timeout=(15,60),stream=True) as r:
       r.raise_for_status()
       if r.status_code!=206 or r.headers.get("Content-Range","").split("/")[0]!=f"bytes {a+done}-{b}":
        raise RuntimeError("Range unsupported: "+str(r.status_code)+" "+r.headers.get("Content-Range",""))
       with part.open("ab") as f:
        for blob in r.iter_content(262144):f.write(blob)
      assert part.stat().st_size==b-a+1
      return
    except requests.exceptions.RequestException:
      if retry==2: raise
with ThreadPoolExecutor(max_workers=10) as pool:
 for i,_ in enumerate(pool.map(run,range(N))):
    if i%8==0: print("range",i+1,"of",N,flush=True)
if (W/name).is_file(): sys.exit(0)
h=hashlib.md5(); sh=hashlib.sha256()
dst=W/(name+".hf-assembled")
with dst.open("wb") as f:
 for i in range(N):
    blob=(folder/str(i)).read_bytes()
    f.write(blob);h.update(blob);sh.update(blob)
assert base64.b64encode(h.digest()).decode()==md5
assert dst.stat().st_size==total
dst.replace(W/name)
print("VERIFIED",name,total,sh.hexdigest(),flush=True)
