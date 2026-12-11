"""Fetch a mirror, require the author's Content-Length and GCS MD5 plus independently listed SHA before publication."""
import base64,hashlib,os,sys
from pathlib import Path
import requests
name=sys.argv[1]
N=Path(sys.argv[2])
remote="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/"+name
head=requests.head(remote,timeout=16)
head.raise_for_status()
size=int(head.headers["content-length"])
digest=head.headers["x-goog-hash"].split("md5=")[-1]
sha={"eva_vit_g.pth":"99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f",
"blip2_pretrained.pth":"f31f96e4a97ce9ac7a140ea1961b8a871822ae1cd0a23f0f1122fbefd70db9f0"}[name]
part=N/(name+".hfpart")
url="https://hf-mirror.com/utnah/clip/resolve/main/"+name
with requests.get(url,stream=True,timeout=(12,90)) as r:
 r.raise_for_status()
 with part.open("wb") as f:
  for b in r.iter_content(1<<20): f.write(b)
assert part.stat().st_size==size
m=hashlib.md5();s=hashlib.sha256()
with part.open("rb") as f:
 for b in iter(lambda:f.read(4<<20),b""): m.update(b);s.update(b)
assert base64.b64encode(m.digest()).decode()==digest
assert s.hexdigest()==sha
part.replace(N/name)
print(name,size,digest,s.hexdigest(),flush=True)
