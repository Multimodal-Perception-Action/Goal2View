import hashlib
from pathlib import Path
import tarfile
import time

root=Path(__file__).resolve().parent
out=root/'results'
while not (out/'instance-pairs.csv').exists() or not (out/'checksums.txt').exists():
    for name in ('verify-release.log','instance-readout.log','report.log'):
        if 'Traceback' in (root/name).read_text(errors='replace'):
            raise RuntimeError(name)
    time.sleep(5)
names=['full-episodes.csv','full-summary.csv','full-paired.csv','full-scenes.csv','full-结果.md',
       'checksums.txt','instance-pairs.csv','validation.json']
tmp=out/'download.tmp'
with tarfile.open(tmp,'w:gz',compresslevel=6) as tar:
    for name in names:tar.add(out/name,arcname=name,recursive=False)
tmp.replace(out/'full-release.tgz')
print(hashlib.sha256((out/'full-release.tgz').read_bytes()).hexdigest(),flush=True)
