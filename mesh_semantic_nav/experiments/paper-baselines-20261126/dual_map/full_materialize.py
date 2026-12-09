"""106 side of a resumable HSSD transfer. Signed download URLs are read only from stdin."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse
import requests

E=Path(__file__).resolve().parents[1]
BASE=E/"full-data-v1"
DST=BASE/"scene_datasets/hssd-hab"
RELEASE=E.parents[1]/"datasets/navigation-benchmarks-20261125"
PILOT=E/"pilot-data/scene_datasets/hssd-hab"
thread_state=threading.local()


def put_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2))
    tmp.replace(path)


def verify(path,r):
    if not path.is_file() or path.stat().st_size!=r["bytes"]: return False
    digest=hashlib.sha256() if r["lfs_sha256"] else hashlib.sha1(("blob %d\0"%r["bytes"]).encode())
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()==(r["lfs_sha256"] or r["git_blob"])


def copy_valid(source,target,row):
    if not verify(source,row):return False
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_name(target.name+".part")
    shutil.copyfile(source,tmp)
    if not verify(tmp,row):raise ValueError(("copy digest",row["path"]))
    tmp.replace(target)
    return True


def refs(value):
    if isinstance(value,dict):
        for key,v in value.items():
            if key in ("render_asset","collision_asset","mesh_filepath") and isinstance(v,str):yield v
            else:yield from refs(v)
    elif isinstance(value,list):
        for v in value:yield from refs(v)


def audit_references(rows):
    audit=json.loads((BASE/"original-config-audit.json").read_bytes())
    assert not audit["critical"]
    allowed={(row["configuration"],str((DST/row["target"]).resolve())):row
             for row in audit["unpublished_manipulation_receptacles"]}
    paths={str((DST/r["path"]).resolve()) for r in rows}
    omitted=[]
    for r in rows:
        if r["path"].endswith(".object_config.json"):
            cfg=DST/r["path"]
            for ref in refs(json.loads(cfg.read_bytes())):
                target=str((cfg.parent/ref).resolve())
                if target not in paths:
                    row=allowed.get((r["path"],target))
                    if row is None:raise ValueError(("unverified navigation dependency",r["path"],ref))
                    omitted.append(row["target"])
    return sorted(set(omitted))


def pilot_gate():
    frozen=set((E/"frozen/smoke-ids.txt").read_text().split())
    assert len(frozen)==12
    for method in ("official","dual"):
        for key in sorted(frozen):
            path=E/"official-run/paired-v1/pilot"/method/(key+".json")
            if not path.is_file():return False
            d=json.loads(path.read_bytes())
            if d["key"]!=key or d["method"]!=method or d["success"] not in (0.,1.) or not math.isfinite(d["spl"]):
                raise ValueError(("invalid pilot outcome",key,method))
    return True


def rows_for_scene(manifest,scene):
    templates=set(manifest["scene_templates"][scene])
    rows=[r for r in manifest["files"] if Path(r["path"]).name.partition(".")[0] in templates]
    extra=BASE/"supplemental-objects.json"
    if extra.exists():rows.extend(r for r in json.loads(extra.read_bytes()) if r["owner"] in templates)
    return rows


def stage_config(scene):
    source_manifest=json.loads((RELEASE/"release-index.json").read_bytes())
    src="hssd/habitat/"
    names={"hssd-hab.scene_dataset_config.json","semantics/hssd-hab_semantic_lexicon.json",
        f"scenes/{scene}.scene_instance.json",f"stages/{scene}.glb",f"stages/{scene}.stage_config.json",
        f"semantics/scenes/{scene}.semantic_config.json"}
    reports={}
    for i in source_manifest["files"]:
        name=i["dest"][len(src):]
        if i["dest"].startswith(src) and name in names:
            r={"path":name,"bytes":i["size"],"lfs_sha256":i["sha256"],"git_blob":i["git_blob"]}
            if not verify(DST/name,r) and not copy_valid(RELEASE/i["dest"],DST/name,r):
                raise ValueError(("scene dependency hash",name))
            reports[name]=r["bytes"]
    assert set(reports)==names
    return reports


def git_blobs(missing):
    repo=BASE/"git-metadata.git"
    plain=[r for r in missing if not r["lfs_sha256"]]
    if not repo.is_dir() or not plain:return
    proc=subprocess.run(["git",f"--git-dir={repo}","cat-file","--batch"],
        input=("".join(r["git_blob"]+"\n" for r in plain)).encode(),stdout=subprocess.PIPE,check=True)
    from io import BytesIO
    blocks=BytesIO(proc.stdout)
    for row in plain:
        header=blocks.readline().split()
        if header==[row["git_blob"].encode(),b"missing"]:continue
        if header!=[row["git_blob"].encode(),b"blob",str(row["bytes"]).encode()]:raise ValueError("invalid git batch")
        data=blocks.read(row["bytes"])
        assert blocks.read(1)==b"\n"
        target=DST/row["path"];target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name(target.name+".part");tmp.write_bytes(data)
        if not verify(tmp,row):raise ValueError(("Git blob mismatch",row["path"]))
        tmp.replace(target)


def missing_for(rows):
    missing=[]
    for r in rows:
        target=DST/r["path"]
        if not verify(target,r) and not copy_valid(PILOT/r["path"],target,r):
            missing.append(r)
    git_blobs(missing)
    return [r for r in missing if not verify(DST/r["path"],r)]


def fetch(job,row):
    url=job["href"];host=urlparse(url).hostname
    if urlparse(url).scheme!="https" or not host or not (host.endswith((".hf.co",".huggingface.co",".amazonaws.com",".xethub.com")) or host in {"hf-mirror.com","huggingface.co"}):
        return "unexpected download host"
    target=DST/row["path"]
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_name(target.name+".part")
    if verify(target,row):return None
    if not hasattr(thread_state,"session"):thread_state.session=requests.Session()
    error=None
    for attempt in range(4):
        try:
            with thread_state.session.get(url,timeout=(8,50),stream=True) as resp:
                if resp.status_code!=200:
                    error="HTTP "+str(resp.status_code)
                    if resp.status_code==429:time.sleep(min(120,int(resp.headers.get("Retry-After","15"))))
                    if resp.status_code in (401,403,404):return error
                    continue
                with tmp.open("wb") as f:
                    for block in resp.iter_content(chunk_size=256*1024):f.write(block)
            if not verify(tmp,row):raise ValueError("digest mismatch")
            tmp.replace(target)
            return None
        except (requests.RequestException,OSError,ValueError) as exc:
            error=type(exc).__name__
            time.sleep(2+attempt)
    return error


def main():
    p=argparse.ArgumentParser();p.add_argument("operation",choices=["gate","plan","fetch","import","finalize"]);p.add_argument("scene",nargs="?");args=p.parse_args()
    if args.operation=="gate":
        print(json.dumps({"passed":pilot_gate()}));return
    import fcntl
    hold=(BASE/"transfer-operations.lock").open("a")
    fcntl.flock(hold,fcntl.LOCK_EX)
    m=json.loads((BASE/"assets-manifest.json").read_bytes())
    assert not m["incomplete_templates"] and args.scene in m["scene_ids"]
    rows=rows_for_scene(m,args.scene)
    if args.operation=="plan":
        stage_config(args.scene)
        print(json.dumps([r["path"] for r in missing_for(rows)]));return
    if args.operation=="import":
        import tarfile
        by_path={r["path"]:r for r in rows}
        if not pilot_gate():raise ValueError("pilot gate pending")
        with tarfile.open(mode="r|",fileobj=sys.stdin.buffer) as tar:
            for member in tar:
                row=by_path[member.name]
                if not member.isfile() or member.size!=row["bytes"]:raise ValueError("bad relay member")
                target=DST/member.name
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp=target.with_name(target.name+".part")
                with tmp.open("wb") as dst:shutil.copyfileobj(tar.extractfile(member),dst)
                if not verify(tmp,row):raise ValueError(("relay digest",row["path"]))
                tmp.replace(target)
        print("{}");return
    if args.operation=="fetch":
        if not pilot_gate():raise ValueError("pilot gate pending")
        by_path={r["path"]:r for r in rows}
        jobs=json.load(sys.stdin)
        assert len({j["path"] for j in jobs})==len(jobs)
        with cf.ThreadPoolExecutor(max_workers=12) as pool:
            out=list(pool.map(lambda j:fetch(j,by_path[j["path"]]),jobs))
        print(json.dumps({j["path"]:error for j,error in zip(jobs,out) if error}));return
    assets=stage_config(args.scene)
    missing=[r["path"] for r in rows if not verify(DST/r["path"],r)]
    if missing:raise ValueError(("missing files",len(missing),missing[:5]))
    omitted=audit_references(rows)
    digest=hashlib.sha256((BASE/"assets-manifest.json").read_bytes()).hexdigest()
    result=dict(scene=args.scene,all_hashes_verified=True,objects_files=len(rows),object_bytes=sum(r["bytes"] for r in rows),
        other_files=assets,manifest_sha256=digest,revision=m["revision"],unpublished_manipulation_only=omitted)
    put_json(BASE/"ready"/(args.scene+".json"),result)
    print(json.dumps(result))


if __name__=="__main__":
    os.umask(0o077)
    main()
