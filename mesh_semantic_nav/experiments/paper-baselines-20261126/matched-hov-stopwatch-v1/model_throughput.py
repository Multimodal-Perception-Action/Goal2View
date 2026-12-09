"""Probe public distribution routes for one pinned model without transferring credentials."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys
import time
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

revision="8353f7257763bb36ed041413fc54c2b88bb4a3af"
suffix="Amazon-FAR/stopwatch-policy-2b/resolve/"+revision+"/model.safetensors"
urls=["https://huggingface.co/"+suffix,"https://hf-mirror.com/"+suffix,
      "https://modelscope.cn/models/"+suffix]
def test(url):
    start=time.monotonic()
    try:
        req=Request(url,headers={"Range":"bytes=0-1048575","User-Agent":"mesh-nav-reproduction"})
        with urlopen(req,timeout=12) as res:
            content=res.read(1048576)
            print(urlsplit(url).hostname,res.status,res.headers.get("content-range"),len(content),
                  hashlib.sha256(content).hexdigest(),round(time.monotonic()-start,2),flush=True)
    except OSError as exc:
        print(urlsplit(url).hostname,type(exc).__name__,getattr(exc,"code",None),flush=True)
with ThreadPoolExecutor(3) as ex:list(ex.map(test,urls))

