"""Execute fixed hybrid jobs; existing complete records are never overwritten."""
import concurrent.futures,fcntl,json,os,queue,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
protocol=json.loads((ROOT/'frozen-protocol.json').read_text())
guard=(ROOT/'campaign.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
control='--controls' in sys.argv
gpus=[0,2,3,4,5,6,7]
jobs=[]
if control:
    for ds,spec in protocol['controls'].items():jobs.append(dict(dataset=ds,scene=spec['scene'],ids=spec['ids']))
else:
    for ds,spec in protocol['controls'].items():
        checks=json.loads((ROOT/'controls'/('checks-'+ds+'-'+spec['scene']+'.json')).read_text())
        assert len(checks)==2 and all(c['status']=='passed' for c in checks)
    for ds,scenes in protocol['tasks'].items():
        for scene,ids in scenes.items():
            for k in range(0,len(ids),60):jobs.append(dict(dataset=ds,scene=scene,ids=ids[k:k+60]))
q=queue.Queue()
for i,j in enumerate(jobs):j['index']=i;q.put(j)
failures=[];begin=time.monotonic()
def worker(lane):
    while True:
        try:j=q.get_nowait()
        except queue.Empty:return
        stem=('control-' if control else 'job-')+str(j['index']).zfill(3)+'-'+j['dataset']+'-'+j['scene']
        env=dict(os.environ,EVAL_DATASET=j['dataset'],EVAL_SCENE=j['scene'],EVAL_IDS=json.dumps(j['ids']),
                 CUDA_VISIBLE_DEVICES=str(gpus[lane%len(gpus)]),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                 MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',PYTHONDONTWRITEBYTECODE='1')
        argv=[sys.executable,'-u',str(ROOT/'hybrid_worker.py'),j['scene']]+(['--control'] if control else [])
        print('JOB_START',stem,'tasks',2*len(j['ids']),'gpu',gpus[lane%len(gpus)],flush=True)
        with (ROOT/'logs'/(stem+'.log')).open('a') as log:
            child=subprocess.Popen(argv,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            (ROOT/'logs'/(stem+'.pid')).write_text(str(child.pid));code=child.wait()
        complete=all((ROOT/('controls' if control else 'results')/m/j['dataset']/j['scene']/(eid+'.json.gz')).exists()
                     for m in protocol['methods'] for eid in j['ids'])
        if code or not complete:failures.append(dict(job=j,returncode=code,log=stem+'.log'))
        print('JOB_COMPLETE' if code==0 and complete else 'JOB_FAILED',stem,'code',code,flush=True)
        q.task_done()
with concurrent.futures.ThreadPoolExecutor(max_workers=2 if control else 28) as pool:list(pool.map(worker,range(2 if control else 28)))
status=dict(status='failed' if failures else 'complete',failures=failures,jobs=len(jobs),records=2*sum(len(j['ids']) for j in jobs),seconds=time.monotonic()-begin)
(ROOT/('control-status.json' if control else 'campaign-status.json')).write_text(json.dumps(status,indent=2)+'\n')
print('CAMPAIGN_COMPLETE',json.dumps(status),flush=True)
if failures:raise SystemExit(1)
