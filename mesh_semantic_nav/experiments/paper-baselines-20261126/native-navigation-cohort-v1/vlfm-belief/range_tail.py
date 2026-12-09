"""Fetch the EVA tail from a second cache, publishing individual complete ranges only into unclaimed slots."""
from concurrent.futures import ThreadPoolExecutor
import os,sys
from pathlib import Path
import requests
W=Path(sys.argv[1])
name="eva_vit_g.pth"
unit=8<<20
size=2025249237
chunks=(size+unit-1)//unit
primary=W/(name+".mirror-parts")
out=W/"eva-tail"
out.mkdir(exist_ok=True)
url="https://hf-mirror.com/lainxx/eva_vit_g/resolve/main/"+name
def run(i):
 if (W/name).exists() or (primary/str(i)).exists():return
 start=i*unit;end=min((i+1)*unit,size)-1
 temp=out/str(i)
 for _ in range(3):
  have=temp.stat().st_size if temp.exists() else 0
  if have==end-start+1:break
  try:
   with requests.get(url,params={"download":"true","i":i},headers={"range":f"bytes={start+have}-{end}"},timeout=(12,30),stream=True) as r:
    r.raise_for_status()
    assert r.status_code==206 and r.headers.get("content-range","").split("/")[0]==f"bytes {start+have}-{end}"
    with temp.open("ab") as f:
     for b in r.iter_content(262144):f.write(b)
  except requests.exceptions.RequestException:continue
 if temp.stat().st_size==end-start+1:
  try: os.link(temp,primary/str(i))
  except FileExistsError:pass
with ThreadPoolExecutor(max_workers=5) as pool:
 for i in pool.map(run,reversed(range(chunks))):pass
