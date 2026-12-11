import time,requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tomllib
from urllib.parse import urlsplit
d=Path(__file__).resolve().parent
pkg=next(r for r in tomllib.loads((d/"stopwatch-main/uv.lock").read_text())["package"] if r["name"]=="torch")
wheel=pkg["wheels"][0]["url"]
path=urlsplit(wheel).path
urls=[wheel,"https://mirrors.tuna.tsinghua.edu.cn/pypi/web"+path,"https://mirrors.aliyun.com/pypi"+path,
      "https://pypi.tuna.tsinghua.edu.cn"+path,"https://mirror.sjtu.edu.cn/pypi/web"+path]
def test(u):
    try:
        t=time.monotonic()
        with requests.get(u,headers={"Range":"bytes=0-1048575"},timeout=(4,7),stream=True) as resp:
            n=len(resp.raw.read(1048576))
            print(urlsplit(u).hostname,resp.status_code,n,round(time.monotonic()-t,2),flush=True)
    except Exception as e:print(urlsplit(u).hostname,type(e).__name__,flush=True)
with ThreadPoolExecutor(5) as ex:list(ex.map(test,urls))

