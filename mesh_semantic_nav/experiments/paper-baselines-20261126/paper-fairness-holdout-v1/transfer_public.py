"""Fetch pinned public HSSD files through this workstation, verify and batch to 106."""
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import tarfile
import threading
import time
import uuid
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parent
INDEX=json.loads((ROOT/"download-components.json").read_bytes())
CACHE=ROOT/"transfer-cache"
CACHE.mkdir(exist_ok=True)
HOST="lijingxuan@10.28.0.106"
BASE="/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126"
INBOX="/amax/lijingxuan/glmap-runtime/hssd-paired-20261126/paper-fairness-holdout-v1-assets/incoming"
COUNT=8*1024**2
HTTP=threading.local()
def sha(file):
    h=hashlib.sha256()
    with file.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def download(j,lo,hi):
    target=CACHE/(j["oid"]+f".{lo}-{hi}")
    if target.is_file() and target.stat().st_size==hi-lo+1:return target
    if not hasattr(HTTP,"client"):HTTP.client=requests.Session()
    url="https://huggingface.co/datasets/"+j["repo"]+"/resolve/"+j["rev"]+"/"+j["rel"]
    is_range=j["size"]>COUNT
    for attempt in range(5):
        try:
            with HTTP.client.get(url,headers={"Range":f"bytes={lo}-{hi}"} if is_range else {},params={"download":"true","piece":lo,"try":attempt},timeout=(12,45),stream=True) as r:
                r.raise_for_status()
                if is_range:
                    assert r.status_code==206 and r.headers.get("Content-Range","").lower().startswith(f"bytes {lo}-{hi}/")
                temp=target.with_suffix(".part"+str(threading.get_ident()))
                with temp.open("wb") as f:
                    for buf in r.iter_content(1<<18):f.write(buf)
                assert temp.stat().st_size==hi-lo+1
                temp.replace(target)
            return target
        except Exception as exc:
            if attempt==4:raise RuntimeError(j["rel"]+" "+str(lo)+" "+type(exc).__name__) from None
            time.sleep(1+attempt)
def join(j,parts):
    target=CACHE/j["oid"]
    temp=target.with_suffix(".join")
    h=hashlib.sha256()
    with temp.open("wb") as dst:
        for part in parts:
            with part.open("rb") as src:
                for data in iter(lambda:src.read(1<<20),b""):h.update(data);dst.write(data)
    assert temp.stat().st_size==j["size"] and h.hexdigest()==j["oid"]
    temp.replace(target)
    for part in parts:part.unlink()
    return target
def ship(items):
    batch=uuid.uuid4().hex
    package=CACHE/(batch+".tar")
    with tarfile.open(package,"w:") as tar:
        for j in items:tar.add(CACHE/j["oid"],arcname=j["oid"],recursive=False)
    cmds=(["scp","-q","-o","BatchMode=yes","-o","ConnectTimeout=15",str(package),HOST+":"+INBOX+"/"+package.name],
          ["ssh","-nT","-o","ServerAliveInterval=15","-o","ServerAliveCountMax=3","-o","BatchMode=yes","-o","ConnectTimeout=15",HOST,
           "cd "+BASE+" && . official-run/runtime.sh && \"$PY\" paper-fairness-holdout-v1/receive_components.py "+batch])
    for cmd in cmds:
        for index in range(3):
            if subprocess.run(cmd,timeout=1800,stdin=subprocess.DEVNULL).returncode==0:break
            if index==2:raise RuntimeError("transfer failure "+batch)
    for j in items:(CACHE/(j["oid"]+".sent")).touch()
    package.unlink()
    print("VERIFIED ON 106",len(items),sum(j["size"] for j in items),flush=True)
def main():
    jobs=[j for j in INDEX if not (CACHE/(j["oid"]+".sent")).exists()]
    work={}; counts={}; pending={}; output=[]; shipments=[]
    with cf.ThreadPoolExecutor(12) as pool, cf.ThreadPoolExecutor(2) as transfers:
        # Submit native meshes interspersed with scene chunks, keeping remote preparation moving.
        small=[j for j in jobs if j["size"]<=COUNT]; big=[j for j in jobs if j["size"]>COUNT]
        pieces=[]
        for j in jobs:
            if (CACHE/j["oid"]).is_file() and sha(CACHE/j["oid"])==j["oid"]:
                output.append(j);continue
            ranges=[(lo,min(j["size"]-1,lo+COUNT-1)) for lo in range(0,j["size"],COUNT)]
            counts[j["oid"]]=len(ranges);pending[j["oid"]]={}
            pieces.extend((lo//COUNT if j in big else len(pieces)%45,j,lo,hi) for lo,hi in ranges)
        for _,j,lo,hi in sorted(pieces,key=lambda x:x[0]):
            work[pool.submit(download,j,lo,hi)]=(j,lo)
        errs=[]
        def flush():
            if output:shipments.append(transfers.submit(ship,list(output)));output.clear()
        restored=list(output);output.clear()
        for j in restored:
            output.append(j)
            if len(output)>=30 or sum(x["size"] for x in output)>=18*1024**2:flush()
        flush()
        for f in cf.as_completed(work):
            j,lo=work[f]
            try:path=f.result()
            except Exception as e:errs.append(str(e));continue
            parts=pending[j["oid"]];parts[lo]=path
            if len(parts)!=counts[j["oid"]]:continue
            join(j,[parts[k] for k in sorted(parts)])
            output.append(j)
            if len(output)>=30 or sum(x["size"] for x in output)>=18*1024**2:flush()
        flush()
        for f in shipments:f.result()
        if errs:raise RuntimeError(str(errs[:10]))
    print("ALL PUBLIC ASSETS VERIFIED",len(INDEX),flush=True)
if __name__=="__main__":main()

