"""Reuse content-addressed public transfers before falling back to the 106 downloader."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import json
import time
from pathlib import Path
from prepare_assets import OUT,previous,assembled_index,available,build

def prepare():
    lock=(OUT/"asset.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    tasks=json.loads((OUT/"holdout-frozen.json").read_bytes())["tasks"]
    items=json.loads((OUT/"download-components.json").read_bytes())
    index=assembled_index()
    paths=previous.git("ls-tree","-r","--name-only",previous.REV).decode().splitlines()
    def worker(s):
        if (OUT/"assets"/s/"ready.json").exists():return
        root=available(s)
        parts=[(Path(p),j["size"]) for j in items for p in j["paths"] if root in Path(p).parents]
        until=time.monotonic()+1800
        while True:
            missing=sum(not p.is_file() or p.stat().st_size!=size for p,size in parts)
            print(s,"awaiting",missing,"of",len(parts),"pinned files",flush=True)
            if not missing or time.monotonic()>=until:break
            time.sleep(35)
        build(s,paths,index)
    with ThreadPoolExecutor(3) as q:
        pending={q.submit(worker,s):s for s in tasks}
        failures=[]
        for f in as_completed(pending):
            try:f.result()
            except Exception as exc:
                print("ASSET ERROR",pending[f],repr(exc),flush=True)
                failures.append(pending[f])
        if failures:raise SystemExit(",".join(failures))
if __name__=="__main__":prepare()

