"""Read official Git LFS download URLs in batches and stream them to the 106 verifier."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import threading
import time
import requests

HERE=Path(__file__).resolve().parents[1]
REMOTE="/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126"
ENTRY="/amax/lijingxuan/glmap-runtime/env/bin/python "+REMOTE+"/dual_map/full_materialize.py "
HSSD="https://huggingface.co/datasets/hssd/hssd-hab"
CLIENT=threading.local()


def session():
    if not hasattr(CLIENT,"client"):CLIENT.client=requests.Session()
    return CLIENT.client


def ssh(op,scene="",*,data=None,stdin=None,timeout=3600):
    p=subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=10","-o","ServerAliveInterval=20",
                      "lijingxuan@10.28.0.106",ENTRY+op+" "+scene],
        input=data,stdin=stdin,stdout=subprocess.PIPE,timeout=timeout,check=True)
    return json.loads(p.stdout)


def resolve(items):
    resp=None
    for attempt in range(6):
        try:
            resp=session().post(HSSD+".git/info/lfs/objects/batch",json={
                "operation":"download","transfers":["basic"],"objects":
                [{"oid":k,"size":size} for k,size in items]},
                headers={"Accept":"application/vnd.git-lfs+json","Content-Type":"application/vnd.git-lfs+json"},timeout=30)
            if resp.status_code==429:
                time.sleep(min(120,int(resp.headers.get("Retry-After","25"))))
            resp.raise_for_status()
            result={o["oid"]:o["actions"]["download"]["href"] for o in resp.json()["objects"]}
            if set(result)!=set(k for k,_ in items):raise ValueError("Incomplete Git LFS response")
            return result
        except (requests.RequestException,KeyError,ValueError):
            if attempt==5:raise RuntimeError("official batch lookup failed; status "+str(getattr(resp,"status_code",None))) from None
            time.sleep(2+attempt)


def prepare_urls(rows,revision):
    oids=sorted({(r["lfs_sha256"],r["bytes"]) for r in rows if r["lfs_sha256"]})
    chunks=[oids[i:i+100] for i in range(0,len(oids),100)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        signed={key:url for chunk in pool.map(resolve,chunks) for key,url in chunk.items()}
    return [{"path":r["path"],"href":signed.get(r["lfs_sha256"],HSSD+"/resolve/"+revision+"/"+r["path"])} for r in rows]


def via_local(scene,jobs,by_name):
    def one(job):
        row=by_name[job["path"]]
        for attempt in range(5):
            try:
                with session().get(job["href"],timeout=(8,60)) as resp:
                    if resp.status_code==429:time.sleep(min(120,int(resp.headers.get("Retry-After","20"))))
                    resp.raise_for_status()
                    data=resp.content
                digest=hashlib.sha256(data) if row["lfs_sha256"] else hashlib.sha1(("blob %d\0"%len(data)).encode()+data)
                if len(data)!=row["bytes"] or digest.hexdigest()!=(row["lfs_sha256"] or row["git_blob"]):
                    raise ValueError("hash mismatch")
                return row,data
            except (requests.RequestException,ValueError):
                if attempt==4:raise RuntimeError("local HTTPS integrity or transport failure: "+row["path"]) from None
                time.sleep(2+attempt)
    for i in range(0,len(jobs),64):
        with tempfile.TemporaryFile() as tmp:
            with tarfile.open(mode="w",fileobj=tmp) as tar,ThreadPoolExecutor(max_workers=8) as pool:
                for row,content in pool.map(one,jobs[i:i+64]):
                    info=tarfile.TarInfo(row["path"]);info.size=len(content)
                    tar.addfile(info,io.BytesIO(content))
            tmp.seek(0)
            ssh("import",scene,stdin=tmp)


def main():
    p=argparse.ArgumentParser();p.add_argument("--local-relay",action="store_true")
    args=p.parse_args()
    manifest=json.loads((HERE/"full-data-v1/assets-manifest.json").read_bytes())
    def log(*args):print(time.strftime("%F %T"),*args,flush=True)
    if not ssh("gate")["passed"]:raise SystemExit("Both 12-episode samples must finish first.")
    pilots=json.loads((HERE/"frozen/freeze.json").read_bytes())["smoke_scenes"]
    scenes=pilots+sorted(set(manifest["scene_ids"])-set(pilots),key=lambda s:(len(manifest["scene_templates"][s]),s))
    by_name={r["path"]:r for r in manifest["files"]}
    extra=HERE/"full-data-v1/supplemental-objects.json"
    if extra.exists():by_name.update({r["path"]:r for r in json.loads(extra.read_bytes())})
    for scene in scenes:
        missing=ssh("plan",scene)
        log("scene",scene,"missing",len(missing),"bytes",sum(by_name[n]["bytes"] for n in missing))
        for idx in range(0,len(missing),240):
            rows=[by_name[n] for n in missing[idx:idx+240]]
            jobs=prepare_urls(rows,manifest["revision"])
            if args.local_relay:
                via_local(scene,jobs,by_name)
            else:
                failures=ssh("fetch",scene,data=json.dumps(jobs).encode())
                if failures:
                    log("using verified local relay for",len(failures),"files",scene)
                    via_local(scene,[j for j in jobs if j["path"] in failures],by_name)
            log("verified transfer",scene,min(len(missing),idx+len(rows)),"/",len(missing))
        ready=ssh("finalize",scene)
        log("READY",scene,ready["objects_files"],ready["object_bytes"])

if __name__=="__main__":main()
