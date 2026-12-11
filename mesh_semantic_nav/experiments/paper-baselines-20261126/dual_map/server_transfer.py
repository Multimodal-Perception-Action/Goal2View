"""Autonomous 106 worker; source hashes and public revision remain fixed if CDN URLs expire."""
from concurrent.futures import as_completed, ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import parse_qs,urlparse
from full_materialize import BASE, E, fetch, missing_for, pilot_gate, put_json, rows_for_scene, stage_config, verify, DST, audit_references

SCRATCH=Path("/amax/lijingxuan/glmap-runtime/hssd-paired-20261126")
URLS=SCRATCH/"public-asset-redirects.json"

def main():
    import hashlib
    os.umask(0o077)
    m=json.loads((BASE/"assets-manifest.json").read_bytes())
    assert pilot_gate() and not m["incomplete_templates"]
    if "--accept-redirects" in sys.argv:
        urls=json.load(sys.stdin)
        expected={r["lfs_sha256"] for r in m["files"] if r["lfs_sha256"]}
        if set(urls)!=expected:raise ValueError("incomplete public LFS batch")
        put_json(URLS,urls)
        print(len(expected),"public redirects loaded",flush=True)
        return
    lock=(BASE/"server-transfer.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    urls=json.loads(URLS.read_bytes()) if URLS.is_file() else {}
    digest=hashlib.sha256((BASE/"assets-manifest.json").read_bytes()).hexdigest()
    pilots=json.loads((E/"frozen/freeze.json").read_bytes())["smoke_scenes"]
    scenes=pilots+sorted(set(m["scene_ids"])-set(pilots),key=lambda s:(len(m["scene_templates"][s]),s))
    status=dict(complete=[],errors={},expected=len(scenes))
    progress=BASE/"server-status.json"
    def transfer(r):
        fallback="https://hf-mirror.com/datasets/"+m["dataset"]+"/resolve/"+m["revision"]+"/"+r["path"]
        url=urls.get(r["lfs_sha256"],fallback)
        expiry=parse_qs(urlparse(url).query).get("Expires",[])
        if expiry and int(expiry[0])<time.time()+30:url=fallback
        error=fetch({"href":url},r)
        if error and url!=fallback:error=fetch({"href":fallback},r)
        return error
    with (BASE/"transfer-operations.lock").open("a") as op_lock, ThreadPoolExecutor(max_workers=24) as pool:
        for scene in scenes:
            fcntl.flock(op_lock,fcntl.LOCK_EX)
            try:
                mark=BASE/"ready"/(scene+".json")
                if mark.exists():
                    old=json.loads(mark.read_bytes())
                    if old["manifest_sha256"]!=digest or old.get("all_hashes_verified") is not True:raise ValueError("ready manifest mismatch")
                else:
                    sidecars=stage_config(scene)
                    rows=rows_for_scene(m,scene);missing=missing_for(rows)
                    status.update(scene=scene,requested=len(missing),verified=0)
                    put_json(progress,status)
                    print("PREPARING",scene,len(missing),sum(r["bytes"] for r in missing),flush=True)
                    jobs={pool.submit(transfer,r):r for r in missing}
                    errors={}
                    for job in as_completed(jobs):
                        r=jobs[job];err=job.result()
                        if err:errors[r["path"]]=err
                        else:status["verified"]+=1
                        if (status["verified"]+len(errors))%40==0:put_json(progress,status)
                    if errors:raise ValueError(("transfer",errors))
                    for r in rows:
                        file=DST/r["path"]
                        if not verify(file,r):raise ValueError(("hash mismatch",r["path"]))
                    omitted=audit_references(rows)
                    put_json(mark,dict(scene=scene,all_hashes_verified=True,objects_files=len(rows),
                        object_bytes=sum(r["bytes"] for r in rows),other_files=sidecars,manifest_sha256=digest,revision=m["revision"],unpublished_manipulation_only=omitted))
                status["complete"].append(scene)
                print("READY",len(status["complete"]),scene,flush=True)
            except Exception as error:
                status["errors"][scene]=str(error)
                print("ERROR",scene,type(error).__name__,flush=True)
            finally:
                put_json(progress,status)
                fcntl.flock(op_lock,fcntl.LOCK_UN)
    if status["errors"]:raise SystemExit(1)
    URLS.unlink(missing_ok=True)

if __name__=="__main__":main()
