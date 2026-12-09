"""Resumable, disjoint full-cohort jobs with bounded CPU/GPU concurrency."""
import concurrent.futures,fcntl,gzip,json,os,queue,subprocess,sys,threading,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'full-manifest.json').read_text())
assert (ROOT/'frozen-native-protocol.json').is_file()
guard=(ROOT/'campaign.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
gpus=[0,2,3,4,5,6,7];lanes=int(os.environ.get('EVAL_LANES','28'))
jobs=[]
for dataset in ['hssd','mp3d']:
    for scene,ids in manifest['tasks'][dataset].items():
        for offset in range(0,len(ids),32):
            for method,script in [('ovsegdt_gt_mask','ovseg_transfer.py'),('threediff_mesh_stop','floverse_transfer.py')]:
                jobs.append(dict(dataset=dataset,scene=scene,ids=ids[offset:offset+32],method=method,script=script,index=len(jobs)))
dest=ROOT/'execution-plan.json';plan={'lanes':lanes,'gpus':gpus,'jobs':jobs,'note':'Disjoint chunks; policies reset their seed and state for each episode.'}
if dest.exists():assert json.loads(dest.read_text())['jobs']==jobs
else:dest.write_text(json.dumps(plan,indent=2))
with (ROOT/'execution-attempts.jsonl').open('a') as history:
    history.write(json.dumps(dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
        lanes=lanes,gpus=gpus,jobs=len(jobs),resume='Existing completed episodes are skipped; episode seeds and policies are unchanged.'))+'\n')
todo=queue.Queue()
for job in jobs:todo.put(job)
failures=[];mutex=threading.Lock();begin=time.monotonic()
def complete(job):
    return all((ROOT/'results'/job['method']/job['dataset']/job['scene']/(i+'.json.gz')).is_file() for i in job['ids'])
def worker(lane):
    gpu=gpus[lane%len(gpus)]
    while True:
        try:job=todo.get_nowait()
        except queue.Empty:return
        if complete(job):todo.task_done();continue
        stem=f"{job['index']:03d}-{job['method']}-{job['dataset']}-{job['scene']}"
        logpath=ROOT/'logs'/(stem+'.log')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
                 MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',PYTHONDONTWRITEBYTECODE='1',
                 EVAL_DATASET=job['dataset'],EVAL_SCENE=job['scene'],EVAL_IDS=json.dumps(job['ids']))
        print('JOB_START',stem,'GPU',gpu,'tasks',len(job['ids']),flush=True)
        with logpath.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/job['script']),job['scene']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            with mutex:
                (ROOT/'logs'/(stem+'.pid')).write_text(str(child.pid))
            code=child.wait()
        if code!=0 or not complete(job):
            with mutex:failures.append(dict(job=job,returncode=code,log=str(logpath)))
            print('JOB_FAILED',stem,code,flush=True)
        else:print('JOB_COMPLETE',stem,flush=True)
        todo.task_done()
with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as pool:
    list(pool.map(worker,range(lanes)))
(ROOT/'campaign-status.json').write_text(json.dumps({'status':'failed' if failures else 'complete','failures':failures,'seconds':time.monotonic()-begin},indent=2))
if failures:raise SystemExit('Incomplete jobs; see campaign-status.json')
print('FULL_CAMPAIGN_COMPLETE',time.monotonic()-begin,flush=True)
