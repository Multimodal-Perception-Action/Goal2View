"""Stage DovSG's pretrained perception weights in this experiment, with resumable verified downloads."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import requests


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def fetch(entry):
    dest,url,size,sha=entry
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file() and dest.stat().st_size==size:
        actual=digest(dest)
        if sha and actual!=sha:raise ValueError(f"Existing bad digest for {dest}")
        return {"path":str(dest),"bytes":size,"sha256":actual}
    tmp=dest.with_name(dest.name+".part")
    for attempt in range(5):
        try:
            offset=tmp.stat().st_size if tmp.exists() else 0
            if offset==size:break
            if offset>size:raise ValueError(f"Oversize partial {tmp}")
            # Different offset URLs avoid HTTP caches serving a prior Range body.
            rurl=url+("?" if "?" not in url else "&")+f"dovsg_start={offset}"
            with requests.get(rurl,headers={"Range":f"bytes={offset}-"},timeout=(15,120),stream=True) as r:
                r.raise_for_status()
                if r.status_code==206:
                    cr=r.headers.get("Content-Range","")
                    if not cr.startswith(f"bytes {offset}-") or not cr.endswith("/"+str(size)):
                        raise ValueError(f"Wrong server range {cr} for {dest}")
                elif offset or r.status_code!=200:
                    raise ValueError(f"Server refused resume for {dest}")
                with tmp.open("ab") as f:
                    for block in r.iter_content(1024*1024):
                        f.write(block)
            if tmp.stat().st_size==size:break
        except (ValueError,OSError,requests.RequestException) as e:
            print("retry",dest.name,attempt+1,type(e).__name__,str(e).split('?')[0][:150],flush=True)
            if attempt==4:raise
            time.sleep(2**attempt)
    if not tmp.exists() or tmp.stat().st_size!=size:
        raise ValueError(f"Incomplete {dest}")
    actual=digest(tmp)
    if sha and actual!=sha:raise ValueError(f"Digest mismatch for {dest}")
    os.replace(tmp,dest)
    print("verified",dest.name,size,actual,flush=True)
    return {"path":str(dest),"bytes":size,"sha256":actual}


def main(meta,dest):
    raw=json.loads(meta.read_bytes()); entries=[]
    def hf(group,base,folder,allowed):
        for e in raw[group]:
            if e["path"] not in allowed:continue
            entries.append((dest/folder/e["path"],base+e["path"],e["size"],(e.get("lfs") or {}).get("oid")))
    hf("ram","https://hf-mirror.com/spaces/xinyu1205/Recognize_Anything-Tag2Text/resolve/main/","recognize_anything",{"ram_swin_large_14m.pth"})
    hf("sam2","https://hf-mirror.com/facebook/sam2-hiera-large/resolve/main/","segment-anything-2",{"sam2_hiera_large.pt"})
    hf("bert","https://hf-mirror.com/google-bert/bert-base-uncased/resolve/main/","bert-base-uncased",{"model.safetensors","config.json","vocab.txt","tokenizer.json","tokenizer_config.json"})
    for item in raw["lightglue"]:
        entries.append((dest/"torch-hub"/item["name"],item["browser_download_url"],item["size"],None))
    done=[]; errors=[]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        jobs={pool.submit(fetch,e):e for e in entries}
        for job in concurrent.futures.as_completed(jobs):
            try: done.append(job.result())
            except Exception as e: errors.append(dict(file=str(jobs[job][0]),reason=str(e).split('?')[0][:200]))
            (dest/"status.json").write_text(json.dumps(dict(done=done,errors=errors,total=len(jobs)),indent=2))
    if errors:raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("metadata",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.metadata,args.out)
