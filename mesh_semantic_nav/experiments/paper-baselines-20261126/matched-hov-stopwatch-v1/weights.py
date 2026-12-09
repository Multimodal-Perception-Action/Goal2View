"""Pin both original model revisions and verify the SHA-256 for every LFS weight."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import requests

OUT = Path(__file__).resolve().parent / "models"
HOST = "https://hf-mirror.com"

def download(item):
    model, revision, row = item
    rel = row["rfilename"]
    dest = OUT / model / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = f"{HOST}/Amazon-FAR/{model}/resolve/{revision}/{rel}"
    def matches(path):
        if not path.exists() or path.stat().st_size != row["size"]:
            return False
        if "lfs" not in row:
            return True
        sha = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4194304), b""):
                sha.update(block)
        return sha.hexdigest() == row["lfs"]["sha256"]
    if matches(dest):
        return
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        try:
            if row["size"]>64*1024*1024:
                from ranged import finish_ranges
                finish_ranges(url,part,row["size"])
                offset=part.stat().st_size
            if offset < row["size"]:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with requests.get(url, params={"download":"true","attempt":attempt}, headers=headers, stream=True, timeout=(12,60)) as response:
                    response.raise_for_status()
                    append = response.status_code == 206 and offset > 0
                    if append:
                        assert response.headers["Content-Range"].startswith(f"bytes {offset}-")
                    with part.open("ab" if append else "wb") as sink:
                        for block in response.iter_content(1048576):
                            sink.write(block)
            if not matches(part):
                if part.is_file() and part.stat().st_size >= row["size"]:
                    part.rename(part.with_name(part.name + f".bad-{time.time_ns()}"))
                raise IOError("incomplete or incorrect checksum")
            part.replace(dest)
            print("OK", model, rel, row["size"], flush=True)
            return
        except (requests.RequestException, OSError) as ex:
            print("RETRY", model, rel, type(ex).__name__, str(ex).split("?")[0][:180], flush=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

def main():
    work=[]
    for model in ("stopwatch-policy-2b", "stopwatch-perception-4b"):
        folder = OUT / model
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / "_pinned.json"
        if not manifest.exists():
            resp=requests.get(f"{HOST}/api/models/Amazon-FAR/{model}",timeout=25)
            resp.raise_for_status()
            info=resp.json()
            listing=requests.get(f"{HOST}/api/models/Amazon-FAR/{model}/tree/main",timeout=25)
            listing.raise_for_status()
            info["siblings"]=[{"rfilename":r["path"],"size":r["size"],"git_oid":r["oid"],
                               **({"lfs":{"sha256":r["lfs"]["oid"]}} if "lfs" in r else {})}
                              for r in listing.json() if r["type"]=="file"]
            manifest.write_text(json.dumps(info, indent=2))
        info=json.loads(manifest.read_bytes())
        files=[r for r in info["siblings"] if r["rfilename"].endswith((".json",".safetensors",".txt",".jinja",".model"))]
        assert any(r["rfilename"].endswith(".safetensors") for r in files)
        print(model, info["sha"], sum(r["size"] for r in files), flush=True)
        work.extend((model,info["sha"],r) for r in files)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,work))
    print("VERIFIED BOTH MODELS", flush=True)

if __name__ == "__main__":
    main()

