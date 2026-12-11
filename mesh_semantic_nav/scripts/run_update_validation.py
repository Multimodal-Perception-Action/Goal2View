"""Validate revised shared update logic, reusing unchanged query/scoring results."""
from pathlib import Path
import argparse,subprocess,os,json,time,hashlib,traceback
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args()
r=Path(a.root);source=Path(a.source);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);started=time.time();stages=[]
status=out/'status.json';env=dict(os.environ,PYTHONPATH=str(source/'src'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
manifest={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
(out/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
previous=json.loads((r/'artifacts/query60-v1/source_manifest.json').read_text())
required=['src/mesh_semantic_nav/'+x+'.py' for x in ['query_cache','regions','geometry','scoring_geometry','evaluation','bundle','types']]
assert all(manifest[k]==previous[k] for k in required),'Do not reuse query/scoring results after changing their computation'
(out/'unchanged_components.json').write_text(json.dumps({k:manifest[k] for k in required},indent=2))
def run(name,args,limit):
    status.write_text(json.dumps({'state':'running','stage':name,'stages':stages}));t=time.time()
    with (out/f'{name}.log').open('w') as log:subprocess.run([str(r/'core-env/bin/python'),*map(str,args)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=limit,check=True,cwd=source)
    stages.append({'stage':name,'wall_s':time.time()-t})
try:
    run('tests',['-m','pytest',source/'tests','-q',f'--junitxml={out}/tests.xml'],180)
    args=[source/'scripts/replay_effective_updates.py','--bundle',r/'artifacts/scene1-map','--run',r/'artifacts/cache-56-region-cache-v1']
    run('regression',[*args,'--output',out/'regression','--task','dynamic_04_terminal_reselection'],300)
    run('replay',[*args,'--output',out/'replay'],2400)
    status.write_text(json.dumps({'state':'finished','failure':None,'stages':stages,'wall_s':time.time()-started}))
except BaseException as exc:
    status.write_text(json.dumps({'state':'finished','failure':repr(exc),'stages':stages,'wall_s':time.time()-started}));traceback.print_exc();raise
