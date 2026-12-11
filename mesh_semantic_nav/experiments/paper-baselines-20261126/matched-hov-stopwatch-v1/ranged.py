"""Resume a verified wheel using bounded parallel, byte-exact HTTP ranges."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import shutil
import time
from urllib.request import Request, urlopen

def finish_ranges(url,part,size):
    first=part.stat().st_size if part.exists() else 0
    if first>=size:return
    chunk=16*1024*1024
    blocks=[(a,min(a+chunk,size)) for a in range(first,size,chunk)]
    def one(b):
        a,end=b
        path=part.with_name(f"{part.name}.{a}-{end}")
        for i in range(4):
            have=path.stat().st_size if path.exists() else 0
            if have==end-a:return path
            try:
                u=url.replace("https://files.pythonhosted.org","https://mirrors.aliyun.com/pypi") if i%2==0 else url
                if u.startswith("https://hf-mirror.com/"):
                    u+=f"?download=true&segment={a+have}"
                req=Request(u,headers={"Range":f"bytes={a+have}-{end-1}"})
                with urlopen(req,timeout=26) as src:
                    if src.status!=206 or src.headers["Content-Range"]!=f"bytes {a+have}-{end-1}/{size}":
                        raise OSError("incorrect range response")
                    with path.open("ab") as out:
                        shutil.copyfileobj(src,out,256*1024)
            except OSError:
                if i==3:raise
            if path.is_file() and path.stat().st_size==end-a:return path
        raise OSError("short response "+str(a))
    with ThreadPoolExecutor(4) as pool:
        for b,path in zip(blocks,pool.map(one,blocks)):
            with part.open("ab") as out,path.open("rb") as src:
                assert out.tell()==b[0]
                shutil.copyfileobj(src,out,1048576)
            path.unlink()

