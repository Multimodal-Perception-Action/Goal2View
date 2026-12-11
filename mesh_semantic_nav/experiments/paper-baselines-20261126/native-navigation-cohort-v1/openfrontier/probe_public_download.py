from urllib.request import Request,urlopen
from urllib.error import HTTPError
from time import monotonic
from concurrent.futures import ThreadPoolExecutor
rev="899155015275a9b7338c7f4677e19c784e0e5a21"
urls=[f"https://hf-mirror.com/OpenGVLab/InternVL3-2B/resolve/{rev}/model.safetensors?download=true",
      f"https://modelscope.cn/models/OpenGVLab/InternVL3-2B/resolve/master/model.safetensors"]
def probe(url):
    try:
        req=Request(url,headers={"Range":"bytes=650000000-650262143","User-Agent":"OpenFrontier-stage/1.0"})
        start=monotonic()
        with urlopen(req,timeout=18) as res:
            print(url.split("/")[2],res.status,res.headers.get("Content-Range"),len(res.read(262144)),monotonic()-start,flush=True)
    except Exception as err: print(url.split("/")[2],repr(err),flush=True)
with ThreadPoolExecutor(2) as x: list(x.map(probe,urls))
