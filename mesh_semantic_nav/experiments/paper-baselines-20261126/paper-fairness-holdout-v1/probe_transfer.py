"""Check anonymous partial downloads without persisting CDN request URLs."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import requests
from urllib.parse import urlsplit
f="datasets/hssd/hssd-scenes/resolve/05778c2a54a97a827e13b662e48fa6a509d7af00/scenes/103997478_171030525.glb"
def probe(host):
    t=monotonic()
    try:
        with requests.get("https://"+host+"/"+f,params={"download":"true"},headers={"Range":"bytes=0-65535"},stream=True,timeout=(8,20)) as r:
            b=next(r.iter_content(4096),b"")
            print(host,r.status_code,urlsplit(r.url).hostname,len(b),b[:4] if r.status_code in (200,206) else b"",round(monotonic()-t,2),flush=True)
    except Exception as e: print(host,type(e).__name__,round(monotonic()-t,2),flush=True)
with ThreadPoolExecutor(2) as pool:list(pool.map(probe,["huggingface.co","hf-mirror.com"]))

