"""Restore the two frozen scenes' official Habitat assets into an isolated experiment tree."""
import argparse
import concurrent.futures as cf
import filecmp
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request


def verify(path, row):
    if not path.is_file() or path.stat().st_size != row["bytes"]:
        return False
    h = hashlib.sha256() if row["lfs_sha256"] else hashlib.sha1(f"blob {row['bytes']}\x00".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest() == (row["lfs_sha256"] or row["git_blob"])


def fetch(row, dst, manifest):
    path = dst / row["path"]
    if verify(path, row):
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".part")
    hosts = ("hf-mirror.com", "huggingface.co")
    for attempt in range(6):
        host = hosts[attempt % len(hosts)]
        url = f"https://{host}/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/{row['path']}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent":"navigation-benchmark"})
            with urllib.request.urlopen(req, timeout=30) as source, tmp.open("wb") as out:
                for block in iter(lambda: source.read(256*1024), b""):
                    out.write(block)
            if not verify(tmp, row):
                raise ValueError("Digest mismatch")
            tmp.replace(path)
            return
        except (OSError, ValueError):
            if attempt==5:
                raise
            time.sleep(2+attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path, help="Original hssd/habitat directory")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    lock = (base/"prepare-pilot.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((base/"pilot-official-assets.json").read_bytes())
    if manifest["incomplete_templates"]:
        raise ValueError(manifest["incomplete_templates"])
    dst = base/"pilot-data/scene_datasets/hssd-hab"
    dst.mkdir(parents=True, exist_ok=True)
    links = ["hssd-hab.scene_dataset_config.json", "semantics/hssd-hab_semantic_lexicon.json"]
    for sid in manifest["scene_ids"]:
        links.extend([f"scenes/{sid}.scene_instance.json", f"stages/{sid}.stage_config.json",
                      f"stages/{sid}.glb", f"semantics/scenes/{sid}.semantic_config.json"])
    for rel in links:
        path=dst/rel
        source=(args.release/rel).resolve(strict=True)
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():
            if not filecmp.cmp(path,source,shallow=False):
                raise ValueError(f"Unexpected existing asset {path}")
        else:
            tmp=path.with_name(path.name+".copy")
            shutil.copyfile(source,tmp)
            tmp.replace(path)
    errors={}; count=0; total=0
    def status():
        tmp=base/"pilot-assets-progress.tmp"
        tmp.write_text(json.dumps(dict(verified_files=count,expected_files=manifest["file_count"],
                                       bytes_verified=total,errors=errors),indent=2))
        tmp.replace(base/"pilot-assets-progress.json")
    status()
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        jobs={pool.submit(fetch,r,dst,manifest):r for r in manifest["files"]}
        for job in cf.as_completed(jobs):
            r=jobs[job]
            try:
                job.result();count+=1;total+=r["bytes"]
            except Exception as exc:
                errors[r["path"]]=type(exc).__name__
            if (count+len(errors)) % 16==0: status()
    status()
    if errors:
        raise RuntimeError(f"{len(errors)} files incomplete. Rerun to retry.")
    def refs(value):
        if isinstance(value,dict):
            for key,v in value.items():
                if key in ("render_asset","collision_asset","mesh_filepath") and isinstance(v,str):
                    yield v
                else:
                    yield from refs(v)
        elif isinstance(value,list):
            for v in value:yield from refs(v)
    for row in manifest["files"]:
        if row["path"].endswith(".object_config.json"):
            obj=dst/row["path"]
            for ref in refs(json.loads(obj.read_bytes())):
                if not (obj.parent/ref).is_file():
                    raise ValueError(f"Missing object dependency: {obj.name}: {ref}")
    print(f"ASSETS VERIFIED: {count} files, {total} bytes. Simulator load and scoring still require validation.",flush=True)


if __name__=="__main__":
    os.umask(0o077)
    main()
