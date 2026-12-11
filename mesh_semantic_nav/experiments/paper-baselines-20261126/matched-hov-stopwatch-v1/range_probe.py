import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import requests
D=Path(__file__).resolve().parent
m="stopwatch-policy-2b"
revision=json.loads((D/"models"/m/"_pinned.json").read_bytes())["sha"]
def test(i):
    a=1500000000+i*131072
    url=f"https://hf-mirror.com/Amazon-FAR/{m}/resolve/{revision}/model.safetensors"
    start=time.monotonic()
    try:
        with requests.get(url,params={"download":"true","segment":a},headers={"Range":f"bytes={a}-{a+131071}"},stream=True,timeout=(5,12)) as response:
            print(i,response.status_code,response.headers.get("Content-Range"),len(response.raw.read(131072)),round(time.monotonic()-start,2),flush=True)
    except requests.RequestException as ex:print(i,type(ex).__name__,flush=True)
with ThreadPoolExecutor(2) as pool:list(pool.map(test,[0,1]))

