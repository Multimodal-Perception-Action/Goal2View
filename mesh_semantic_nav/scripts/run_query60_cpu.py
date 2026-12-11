"""CPU-only supervised pipeline. Retains each stage log and unique outputs."""
from pathlib import Path
import argparse,json,subprocess,os,time,hashlib,traceback
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args()
r=Path(a.root);source=Path(a.source);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
status=out/'status.json';logs=out/'logs';logs.mkdir()
manifest={f.relative_to(source).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in source.rglob('*') if f.is_file() and '__pycache__' not in f.parts}
(out/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
env=dict(os.environ,PYTHONPATH=str(source/'src'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
python=str(r/'core-env/bin/python');began=time.time();stages=[]
def run(name,args,timeout=900):
    status.write_text(json.dumps({'state':'running','stage':name,'completed':stages,'started':began}))
    t=time.time()
    with (logs/f'{name}.log').open('w') as stream:subprocess.run([python,*map(str,args)],env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout,check=True,cwd=source)
    stages.append({'name':name,'wall_s':time.time()-t})
try:
    run('tests',['-m','pytest',source/'tests','-q',f'--junitxml={out}/tests.xml'],180)
    run('rescore',[source/'scripts/rescore_existing_v3.py','--root',r,'--output',out/'rescoring'])
    run('prepare',[source/'scripts/prepare_query60.py','--bundle',r/'artifacts/scene1-map','--robot',r/'artifacts/cache-56-region-cache-v1/robot_profile.json','--output',out/'inputs'])
    for budget in [262144,1048576]:
        for repeat in range(3):
            methods=['whole','memo','dependency'];methods=methods[repeat:]+methods[:repeat]
            for method in methods:
                name=f'query-{budget}-{repeat}-{method}'
                run(name,[source/'scripts/benchmark_query60_worker.py','--bundle',r/'artifacts/scene1-map','--inputs',out/'inputs','--method',method,'--budget',budget,'--repeat',repeat,'--output',out/'workers'/f'{name}.json'],600)
    run('update-replay',[source/'scripts/replay_effective_updates.py','--bundle',r/'artifacts/scene1-map',
        '--run',r/'artifacts/cache-56-region-cache-v1','--output',out/'update-replay'],2400)
    status.write_text(json.dumps({'state':'finished','failure':None,'stages':stages,'wall_s':time.time()-began,'api_calls':0}))
except BaseException as exc:
    status.write_text(json.dumps({'state':'finished','failure':repr(exc),'stages':stages,'wall_s':time.time()-began}));traceback.print_exc();raise
