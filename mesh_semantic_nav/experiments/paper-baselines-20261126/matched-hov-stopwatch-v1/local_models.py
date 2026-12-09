"""Cache verified immutable model releases on the node-local volume for worker restarts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

D=Path(__file__).resolve().parent
def main():
    target=Path(os.environ["W"])/"matched-stopwatch-models"
    target.mkdir(exist_ok=True)
    jobs=[]
    revisions={}
    for src in sorted((D/"models").iterdir()):
        meta=json.loads((src/"_pinned.json").read_text())
        revisions[src.name]=meta["sha"]
        dest=target/src.name
        dest.mkdir(exist_ok=True)
        for r in meta["siblings"]:
            name=r["rfilename"]
            if not name.endswith((".json",".safetensors",".txt",".jinja",".model")):
                continue
            jobs.append((src/name,dest/name,r))
    def copy(job):
        src,dst,r=job
        temp=dst.with_name(dst.name+".copy")
        shutil.copyfile(src,temp)
        assert temp.stat().st_size==r["size"]
        if "lfs" in r:
            with temp.open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==r["lfs"]["sha256"]
        else:
            assert temp.read_bytes()==src.read_bytes()
        os.replace(temp,dst)
    tic=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(copy,jobs))
    tmp=target/"release.partial"
    tmp.write_text(json.dumps(revisions))
    tmp.replace(target/"release.json")
    print("NODE_LOCAL_READY",len(jobs),round(time.monotonic()-tic,1),flush=True)
if __name__=="__main__":main()

