"""Resume verified parallel byte ranges, using the public origin and its MD5."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import base64
import os
import sys
from pathlib import Path
import requests
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter
from time import monotonic

name = sys.argv[1]
W = Path(sys.argv[2])
url = "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/" + name
resp = requests.head(url, timeout=12)
resp.raise_for_status()
size = int(resp.headers["content-length"])
digest = resp.headers["x-goog-hash"].split("md5=")[-1]
if len(base64.b64decode(digest)) != 16:
    raise ValueError("Author origin did not provide MD5")
parts = W / (name + ".parts")
parts.mkdir(parents=True, exist_ok=True)
unit = 4 << 20
def part(i):
    start, stop = unit*i, min(size,(i+1)*unit)-1
    f = parts / str(i)
    if f.exists() and f.stat().st_size == stop-start+1: return
    done=f.stat().st_size if f.exists() else 0
    if done > stop-start+1: raise RuntimeError(str(f))
    with requests.Session() as sess:
        sess.mount("https://", HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.6)))
        with sess.get(url,headers={"Range":f"bytes={start+done}-{stop}"},timeout=(12,40),stream=True) as r:
            r.raise_for_status()
            assert r.status_code==206 and r.headers["Content-Range"].split("/")[0]==f"bytes {start+done}-{stop}",r.headers
            with f.open("ab") as out:
                for b in r.iter_content(262144): out.write(b)
    assert f.stat().st_size == stop-start+1
mark = monotonic()
n=(size+unit-1)//unit
print("bytes",size,"md5",digest,"parts",n,flush=True)
with ThreadPoolExecutor(max_workers=12) as pool:
    for i,_ in enumerate(pool.map(part,range(n))):
        if i%16==0: print("verified parts",i+1,"elapsed",round(monotonic()-mark),flush=True)
temp = W / (name+".assembling")
hashes = md5()
with temp.open("wb") as dest:
    for i in range(n):
        blob=(parts/str(i)).read_bytes()
        hashes.update(blob)
        dest.write(blob)
assert base64.b64encode(hashes.digest()).decode()==digest
temp.replace(W/name)
print("VERIFIED",name,size,flush=True)
