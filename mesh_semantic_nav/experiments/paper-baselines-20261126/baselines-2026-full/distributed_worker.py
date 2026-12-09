"""Execute a fixed, disjoint host assignment without changing the frozen policies."""
import concurrent.futures,fcntl,json,os,queue,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HOST=sys.argv[1];assert HOST in ['105','106']
COORD=Path('/storage/users/zejian/dualstance-review-20261201-105/coordination')
plan=json.loads((COORD/'distributed-plan.json').read_text())
assert plan['control_audit_status']=='passed'
spec=plan['hosts'][HOST];jobs=spec['jobs'];gpus=spec['gpus'];lanes=spec['lanes']
if HOST=='105':assert all(j['method']=='ovsegdt_gt_mask' and j['dataset']=='mp3d' for j in jobs)
guard=(ROOT/'campaign.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
todo=queue.Queue()
for job in jobs:todo.put(job)
failures=[];begin=time.monotonic()
def complete(job):
    return all((ROOT/'results'/job['method']/job['dataset']/job['scene']/(i+'.json.gz')).is_file() for i in job['ids'])
def worker(lane):
    gpu=gpus[lane%len(gpus)]
    while True:
        try:job=todo.get_nowait()
        except queue.Empty:return
        if complete(job):todo.task_done();continue
        stem=f"host-{HOST}-{job['index']:03d}-{job['method']}-{job['scene']}"
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
                 MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',PYTHONDONTWRITEBYTECODE='1',
                 EVAL_DATASET=job['dataset'],EVAL_SCENE=job['scene'],EVAL_IDS=json.dumps(job['ids']))
        print('JOB_START',stem,'GPU',gpu,'tasks',len(job['ids']),flush=True)
        with (ROOT/'logs'/(stem+'.log')).open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/job['script']),job['scene']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            (ROOT/'logs'/(stem+'.pid')).write_text(str(child.pid))
            code=child.wait()
        if code!=0 or not complete(job):
            failures.append(dict(job=job,returncode=code,log=stem+'.log'))
            print('JOB_FAILED',stem,code,flush=True)
        else:print('JOB_COMPLETE',stem,flush=True)
        todo.task_done()
with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as pool:list(pool.map(worker,range(lanes)))
result=dict(host=HOST,status='failed' if failures else 'complete',failures=failures,
            assigned_tasks=sum(len(j['ids']) for j in jobs),seconds=time.monotonic()-begin)
target=COORD/('distributed-status-'+HOST+'.json');tmp=target.with_suffix('.tmp')
tmp.write_text(json.dumps(result,indent=2));tmp.replace(target)
print('HOST_COMPLETE',json.dumps(result),flush=True)
if failures:raise SystemExit(1)
