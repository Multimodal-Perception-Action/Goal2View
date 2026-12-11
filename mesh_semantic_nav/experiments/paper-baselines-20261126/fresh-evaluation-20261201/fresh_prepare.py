import sys,os,json,types,importlib.util,shutil,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
E=Path(os.environ['E'])
manifest=json.loads((ROOT/'fresh-frozen.json').read_text())
assert len(manifest['selected'])==5 and not manifest['read_errors']
(ROOT/'holdout-frozen.json').write_bytes((ROOT/'fresh-frozen.json').read_bytes())
(ROOT/'maps').mkdir(exist_ok=True)
snap=ROOT/'frozen-method';snap.mkdir(exist_ok=True)
hashes={}
shared=Path('/amax/shared/DualStance-paper-review/experiments/paper-baselines-20261126')
files=['final-stop-height-v1/run.py','final-stop-height-v1/frozen_policy.py','final-stop-height-v1/frozen_nav.py','mp3d-multifloor-v1/surface.py','instance-observability-v1/observability.py','dual_map/hssd_policy.py']
for rel in files:
 a=(E/rel).read_bytes();b=(shared/rel).read_bytes()
 assert a==b,rel
 hashes[rel]=hashlib.sha256(b).hexdigest()
 (snap/Path(rel).name).write_bytes(b)
(ROOT/'method-sha256.json').write_text(json.dumps(hashes,indent=2))
os.environ['W']=str(ROOT/'runtime-assets')
fake=types.ModuleType('freeze');fake.OUT=ROOT;fake.E=E;sys.modules['freeze']=fake
spec=importlib.util.spec_from_file_location('fresh_assets',E/'paper-fairness-holdout-v1/prepare_assets.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

original_fetch=mod.previous.fetch
def ranged_fetch(repo,rev,name,target,digest,size):
 if size<64*1024*1024:return original_fetch(repo,rev,name,target,digest,size)
 if target.exists() and target.stat().st_size==size and hashlib.sha256(target.read_bytes()).hexdigest()==digest:return
 import subprocess
 tmp=target.with_suffix(target.suffix+'.ranged')
 url=f'https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{name}?download=true'
 args=['aria2c','-x','16','-s','16','-k','1M','--lowest-speed-limit=10K','--max-tries=8','--retry-wait=3','--connect-timeout=10','--timeout=60','--file-allocation=none','--summary-interval=0','--console-log-level=warn','--auto-file-renaming=false','--allow-overwrite=true','--dir='+str(tmp.parent),'--out='+tmp.name,url]
 subprocess.run(args,check=True)
 assert tmp.stat().st_size==size and hashlib.sha256(tmp.read_bytes()).hexdigest()==digest,name
 tmp.replace(target)
mod.previous.fetch=ranged_fetch

names=mod.previous.git('ls-tree','-r','--name-only',mod.previous.REV).decode().splitlines()
index=mod.assembled_index()
(ROOT/'assembly-pointers.json').write_text(json.dumps({f'scenes/{s}.glb':index[f'scenes/{s}.glb'] for s in manifest['selected']},indent=2))
print('ASSEMBLY_BYTES',sum(index[f'scenes/{s}.glb']['size'] for s in manifest['selected']),flush=True)
with ThreadPoolExecutor(5) as pool:
 list(pool.map(lambda s:mod.build(s,names,index),[s for s in manifest['selected'] if not (ROOT/'assets'/s/'ready.json').exists()]))
print('ALL_ASSETS_READY',flush=True)
