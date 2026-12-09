"""Mirror authored USD layer dependencies; built-in MDL shaders stay with Isaac."""
from pathlib import Path
from urllib.parse import urljoin
import urllib.request
import hashlib
import json
import time
import os
from mesh_semantic_nav.usd_runtime import ensure_offline_usd
Sdf=ensure_offline_usd()
if os.environ.get('MESHNAV_DOWNLOAD_PROXY'):
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({'https':os.environ['MESHNAV_DOWNLOAD_PROXY']})))
ROOT=Path('/amax/lijingxuan/glmap-runtime/mesh-semantic-nav-20261112')
BASE='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/'
LOCAL=ROOT/'assets/nvidia'
queue=[LOCAL/'Isaac/Robots/NVIDIA/Jetbot/jetbot.usd',LOCAL/'Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd']
if not all(p.exists() for p in queue):raise FileNotFoundError('Run prefetch_assets.py before resolving USD layers')
seen=set(); records=[]
while queue:
    path=queue.pop(0)
    if path in seen: continue
    seen.add(path); layer=Sdf.Layer.FindOrOpen(str(path))
    if layer is None: raise RuntimeError('Unreadable USD '+str(path))
    url=BASE+path.relative_to(LOCAL).as_posix()
    refs=layer.GetExternalReferences()
    for ref in refs:
        if not ref.lower().endswith(('.usd','.usda','.usdc')): continue
        target_url=urljoin(url,ref)
        if not target_url.startswith(BASE): raise ValueError('Unexpected external model source')
        target=LOCAL/target_url[len(BASE):]; target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(target_url,timeout=60) as response:
                        data=response.read()
                        expected=response.headers.get('Content-Length')
                        if expected and len(data)!=int(expected): raise RuntimeError('Truncated USD layer')
                    target.with_suffix('.partial').write_bytes(data); target.with_suffix('.partial').replace(target); break
                except Exception:
                    if attempt==3: raise
                    time.sleep(attempt+1)
        queue.append(target)
    records.append({'file':str(path),'url':url,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'references':list(refs)})
(ROOT/'assets/usd-layer-final-manifest.json').write_text(json.dumps(records,indent=2))
print(json.dumps({'usd_layers':len(records),'complete_roots':[str(p) for p in seen if p.name in {'jetbot.usd','go2.usd'}]}))
