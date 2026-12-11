"""Verify transferred public objects and install only files in the local frozen inventory."""
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SCRATCH=Path(os.environ["W"])/"paper-fairness-holdout-v1-assets"
INDEX={j["oid"]:j for j in json.loads((ROOT/"download-components.json").read_bytes())}
def receive(batch):
    if not re.fullmatch("[a-f0-9]{32}",batch):raise ValueError("invalid batch id")
    package=SCRATCH/"incoming"/(batch+".tar")
    with tarfile.open(package,"r:") as t:
        for item in t:
            job=INDEX[item.name]
            dst=sorted(map(Path,job["paths"]))
            assert item.isfile() and item.size==job["size"] and all(SCRATCH in p.parents for p in dst)
            tmp=dst[0].with_name(dst[0].name+"."+batch+".incoming")
            tmp.parent.mkdir(exist_ok=True,parents=True)
            with t.extractfile(item) as stream,tmp.open("wb") as out:
                h=hashlib.sha256()
                for block in iter(lambda:stream.read(1<<20),b""):
                    out.write(block);h.update(block)
            assert h.hexdigest()==item.name
            tmp.replace(dst[0])
            for alt in dst[1:]:
                alt.parent.mkdir(parents=True,exist_ok=True)
                path=alt.with_name(alt.name+"."+batch+".incoming")
                os.link(dst[0],path);path.replace(alt)
    package.unlink()
if __name__=="__main__":receive(sys.argv[1])

