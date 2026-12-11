"""Download public root robot assets without altering prior caches or experiments."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import urllib.request
import time
import os
if os.environ.get('MESHNAV_DOWNLOAD_PROXY'):
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({'https':os.environ['MESHNAV_DOWNLOAD_PROXY']})))
ROOT=Path('/amax/lijingxuan/glmap-runtime/mesh-semantic-nav-20261112')
BASE='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/'
FILES=['Isaac/Robots/NVIDIA/Jetbot/jetbot.usd','Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd']
EXPECTED={FILES[0]:32139993,FILES[1]:8142}
HASHES={FILES[1]:'ba171c972b987d8c8fb7157ccad2ba9c0c1fed105755d2d8af46bef96cc11c6d'}

def fetch(relative):
    output=ROOT/'assets/nvidia'/relative; output.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(5):
      if output.exists():
        if output.stat().st_size!=EXPECTED[relative]: raise RuntimeError('Unexpected asset length')
        break
      try:
        partial=output.with_suffix('.partial'); offset=partial.stat().st_size if partial.exists() else 0
        request=urllib.request.Request(BASE+relative,headers={'Range':f'bytes={offset}-'} if offset else {})
        response=urllib.request.urlopen(request,timeout=120)
        append=bool(offset and response.status==206 and response.headers.get('Content-Range','').startswith(f'bytes {offset}-'))
        if response.status==206 and not append: raise RuntimeError('Invalid range response')
        with response, partial.open('ab' if append else 'wb') as stream:
            shutil.copyfileobj(response,stream)
        if partial.stat().st_size!=EXPECTED[relative]: raise RuntimeError('Incomplete model download')
        partial.replace(output)
      except Exception:
        if attempt==4: raise
        time.sleep(1+attempt)
    digest=hashlib.sha256(output.read_bytes()).hexdigest()
    if relative in HASHES and digest!=HASHES[relative]:raise RuntimeError('Robot asset hash mismatch')
    return {'url':BASE+relative,'local':str(output),'bytes':output.stat().st_size,
            'sha256':digest,'scope':'root_USD; run prefetch_usd_layers.py for authored USD dependencies'}

with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(fetch,FILES))
(ROOT/'assets/robot-roots-final-manifest.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results))
