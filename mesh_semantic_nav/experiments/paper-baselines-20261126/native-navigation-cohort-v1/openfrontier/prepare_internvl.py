"""Stage only public InternVL files. This script cannot download SAM3 or open scene files."""
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import json, hashlib, os, sys
W = Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
target = W / "OpenFrontier-main/OpenGVLab/InternVL3-2B"
repo = "OpenGVLab/InternVL3-2B"
target.mkdir(exist_ok=True,parents=True)
def fetch_follow(url, timeout=30):
    return urlopen(Request(url,headers={"User-Agent":"OpenFrontier-asset-setup/1.0"}),timeout=timeout)
# This is a public model. The source is fixed to the model author's official Hugging Face repository.
source = "https://huggingface.co"
if sys.argv[1:] == ["--public-mirror"]:
    # The pinned manifest comes directly from the public model owner's Hugging Face API.
    # This branch accepts no user-supplied repo and never handles restricted checkpoints.
    source = "https://hf-mirror.com"
    manifest = json.loads(Path(__file__).with_name("internvl-public-manifest.json").read_bytes())
    assert manifest["modelId"] == repo and manifest["sha"] == "899155015275a9b7338c7f4677e19c784e0e5a21"
else:
    with fetch_follow(f"{source}/api/models/{repo}/revision/main?blobs=true",timeout=12) as stream:
        manifest = json.load(stream)
rev = manifest["sha"]
records = []
def get_file(row):
    name=row["rfilename"]
    sha=row.get("lfs",{}).get("sha256")
    if name.startswith(".") or "/" in name or not name.endswith((".model",".json",".safetensors",".py",".txt")):
        return
    dest = target / name
    blob = target / (name+".part")
    def verified(file):
        if file.stat().st_size != row["size"]: return False
        if sha:
            h=hashlib.sha256()
        else:
            h=hashlib.sha1(b"blob "+str(row["size"]).encode()+bytes([0]))
        with file.open("rb") as stream:
            for part in iter(lambda:stream.read(1024*1024),b""): h.update(part)
        return h.hexdigest() == (sha or row["blobId"])
    if not dest.is_file():
        h=hashlib.sha256()
        with fetch_follow(f"{source}/{repo}/resolve/{rev}/{quote(name)}", 90) as stream, blob.open("wb") as out:
            while True:
                buf=stream.read(1024*1024)
                if not buf: break
                h.update(buf)
                out.write(buf)
        if not verified(blob): raise ValueError(name+" checksum or byte count")
        blob.replace(dest)
    elif not verified(dest): raise ValueError(name+" existing checksum mismatch")
    print(name,dest.stat().st_size,flush=True)
    return {"file":name,"bytes":row["size"],"upstream_sha256":sha}
with ThreadPoolExecutor(max_workers=3) as workers:
    records = [x for x in workers.map(get_file,manifest["siblings"]) if x]
(target/"frozen-revision.json").write_text(json.dumps(dict(repo=repo,revision=rev,files=records),indent=2))
