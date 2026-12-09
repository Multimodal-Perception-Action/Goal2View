import concurrent.futures
import os
import urllib.request
import time
routes={"google":"https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth","hub":"https://huggingface.co/utnah/clip/resolve/main/eva_vit_g.pth","hf-mirror":"https://hf-mirror.com/lainxx/eva_vit_g/resolve/main/eva_vit_g.pth?download=true"}
def test(pair):
 name,url=pair
 try:
  start=time.perf_counter()
  req=urllib.request.Request(url,headers={"Range":"bytes=1782579200-1783627775"})
  with urllib.request.urlopen(req,timeout=12) as r:
   size=len(r.read(1<<20))
   print(name,r.status,size,round(time.perf_counter()-start,2),r.headers.get("Content-Range"),flush=True)
 except Exception as e:print(name,type(e).__name__,str(e)[:150],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as p:list(p.map(test,routes.items()))
