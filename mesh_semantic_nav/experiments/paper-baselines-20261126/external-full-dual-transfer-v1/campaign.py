import csv,hashlib,itertools,json,os,subprocess,sys,threading,fcntl,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    path=E/'instance-observability-v1/protocol.json'
    prior=json.loads(path.read_bytes())
    assert prior['policy_sha256']=='deece961d47796887eab05c3bdebf82e6232605c0c5b82c4dc86cf5ed636cb13'
    for f in ['station_policy.py','observability.py']:
        assert digest(path.parent/f)==prior['sources'][f]
    sources=[ROOT/f for f in ['worker.py','transfer.py','campaign.py']]+[E/'category-all-standpoints-v1'/f for f in ['policies.py','bounded_view.py','episode.py']]+[E/'pool-planner-cross-v1/route_run.py',path]
    spec=dict(primary='views_recovery',primary_policy=prior['policy_sha256'],sources={str(p.relative_to(E)):digest(p) for p in sources},
              tasks=prior['tasks'],methods=['mapg','ok_robot','bim','mt_eqa_224','partnr_shared','hovsg','habitat_snap'],
              endpoint=prior['endpoint'],control='shared all-instance candidate digest, original actions, identical actual-pose stop and recovery')
    spec['run_sha256']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    dest=ROOT/'protocol.json'
    if dest.is_file():assert json.loads(dest.read_bytes())==spec
    else:dest.write_text(json.dumps(spec,indent=1))
    return spec
def run_one(stage,ds,scene,lane):
    log=ROOT/'logs'/stage/lane/ds/(scene+'.log');log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        args=['bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),str(ROOT/'worker.py'),stage,ds,scene,lane]
        cores=sorted(os.sched_getaffinity(0)); idx=int(hashlib.sha256('/'.join([scene,ds,lane]).encode()).hexdigest()[:8],16)%len(cores)
        subset=[cores[(idx+i)%len(cores)] for i in range(3)]
        args=['taskset','-c',','.join(map(str,subset)),*args]
        for attempt in range(2):
            r=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            if not r.returncode:break
        else:
            print('FAILED',stage,ds,scene,lane,flush=True)
            raise RuntimeError(str(log))
def lane_run(spec,stage,lane,workers):
    scenes=[list(spec['tasks'][d][stage]) for d in ['hssd','mp3d']]
    jobs=[(d,s) for pair in itertools.zip_longest(*scenes) for d,s in zip(['hssd','mp3d'],pair) if s is not None]
    with ThreadPoolExecutor(workers) as executor:
        futures=[executor.submit(run_one,stage,d,s,lane) for d,s in jobs]
        for fut in futures:fut.result()
def main():
    spec=freeze()
    for stage in ['pilot','full']:
        done=ROOT/(stage+'.done')
        if done.exists():continue
        lanes={'fast':14,'view':10}
        if stage=='pilot':lanes['check']=4
        with ThreadPoolExecutor(len(lanes)) as p:
            fs=[p.submit(lane_run,spec,stage,l,n) for l,n in lanes.items()]
            for f in fs:f.result()
        for ds in ['hssd','mp3d']:
            for scene,ids in spec['tasks'][ds][stage].items():
                for m in spec['methods']+(['views_recovery'] if stage=='pilot' else []):
                    for i in ids:assert (ROOT/'runs'/m/ds/scene/(i+'.json.gz')).exists()
        done.write_text(spec['run_sha256']);print('COMPLETE',stage,flush=True)
    subprocess.run([sys.executable,str(ROOT/'report.py')],check=True)
if __name__=='__main__':
    with (ROOT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
