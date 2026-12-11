"""Pilot native-rendering parity followed by the same full 2195 episode IDs."""
import concurrent.futures as cf,os,time,subprocess
from layout import *
METHODS=['vlmaps','ovsg','conceptgraphs','clio','dual']
def ready(m,s):
    if m=='dual':return (WORK/'ray-mesh'/(s+'.npz')).exists()
    if m=='clio':return (WORK/'clio-out'/s/'result.json').exists()
    return (WORK/'maps'/m/(s+'.json')).exists()
def run(m,s,phase,fast,audit):
    env=dict(os.environ,MP3D_FAST=str(int(fast)),MP3D_AUDIT=str(int(audit)));env.pop('CUDA_VISIBLE_DEVICES',None)
    with (HERE/'logs'/f'eval-{m}-{phase}-{s}.log').open('a') as log:
        subprocess.run(['bash',str(PREVIOUS/'stage.sh'),str(HERE/'dense_eval.py'),m,phase,s],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
def gate(m):
    for s,ids in F['pilot'].items():
        run(m,s,'pilot',False,False);run(m,s,'pilot',True,True)
        for i in ids:
            fn=Path(m)/s/(i+'.json')
            a=json.loads((WORK/'runs'/fn).read_bytes());b=json.loads((WORK/'audit-runs'/fn).read_bytes())
            for key in ['actions','positions','success','spl','initial','final','plans','length_m','stop']:
                assert a[key]==b[key],(m,s,i,key)
    print('PASSED',m,'12 paired episodes',flush=True)
def main():
    import fcntl
    lock=(HERE/'logs/score.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    data=WORK/'data'
    if not data.exists():data.symlink_to(PREVIOUS/'data',target_is_directory=True)
    assert data.resolve()==(PREVIOUS/'data').resolve()
    started=set();passed=set();tested=set();jobs={};errors=[]
    with cf.ThreadPoolExecutor(12) as pool:
        while len(started)<len(F['full'])*len(METHODS) or jobs:
            for j in list(jobs):
                if not j.done():continue
                m,phase,s=jobs.pop(j)
                try:j.result()
                except Exception as exc:print('ERROR',m,phase,s,repr(exc),flush=True);errors.append((m,phase,s));continue
                if phase=='pilot':passed.add(m)
            for m in METHODS:
                if m not in tested and all(ready(m,s) for s in F['pilot']):
                    jobs[pool.submit(gate,m)]=(m,'pilot','');tested.add(m)
            for s in SCENES:
                for m in METHODS:
                    if len(jobs)>=12:break
                    if m in passed and (m,s) not in started and ready(m,s):
                        jobs[pool.submit(run,m,s,'full',True,False)]=(m,'full',s);started.add((m,s))
            if any(phase=='pilot' for m,phase,s in errors):raise RuntimeError(errors)
            time.sleep(3)
    if errors:raise RuntimeError(errors)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

