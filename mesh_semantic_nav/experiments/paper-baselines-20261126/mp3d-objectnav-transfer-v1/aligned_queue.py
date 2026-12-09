"""Gate each corrected method on identical fast/native trajectories before full evaluation."""
import concurrent.futures as cf,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
D=Path(__file__).resolve().parent;A=D/'aligned-v2';F=json.loads((D/'frozen/freeze.json').read_bytes())
METHODS=['conceptgraphs','ovsg','clio']
def map_ready(m,s):
    loc=A/('clio-out/semantic_maps' if m=='clio' else 'maps/'+m)
    return (loc/(s+'.json')).is_file() and (loc/(s+'.npz')).is_file()
def run(m,s,stage,fast,audit):
    env=dict(os.environ,MP3D_FAST=str(int(fast)),MP3D_AUDIT=str(int(audit)))
    env.pop('CUDA_VISIBLE_DEVICES',None)
    with (D/'logs'/f'aligned-{m}-{stage}-{s}.log').open('a') as log:
        subprocess.run(['bash','stage.sh','aligned_eval.py',m,stage,s],cwd=D,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
def gate(m):
    for s,ids in F['pilot'].items():
        run(m,s,'pilot',False,False);run(m,s,'pilot',True,True)
        for i in ids:
            fn=Path(m)/s/(i+'.json')
            a=json.loads((A/'runs'/fn).read_bytes());b=json.loads((A/'audit-runs'/fn).read_bytes())
            for k in ['actions','positions','success','spl','key','goal','initial','final','plans','stop','length_m']:
                assert a[k]==b[k],(m,s,i,k)
    print('PASSED paired pilot',m,flush=True)
def main():
    dat=A/'data/val/content';dat.mkdir(parents=True,exist_ok=True)
    for p in (D/'data/val/content').glob('*.gz'):
        dst=dat/p.name
        if not dst.exists():shutil.copyfile(p,dst)
        assert hashlib.sha256(dst.read_bytes()).digest()==hashlib.sha256(p.read_bytes()).digest()
    pending=set();accepted=set();completed=set();next_checks=set();jobs={}
    with cf.ThreadPoolExecutor(max_workers=10) as pool:
        while len(completed)<len(F['full'])*len(METHODS):
            for fut in list(jobs):
                if not fut.done():continue
                kind,m,s=jobs.pop(fut);fut.result()
                if kind=='gate':accepted.add(m)
                else:completed.add((m,s))
            for m in METHODS:
                if m not in next_checks and all(map_ready(m,s) for s in F['pilot']):
                    jobs[pool.submit(gate,m)]=('gate',m,'');next_checks.add(m)
            for s in F['full']:
                for m in METHODS:
                    if len(jobs)>=10:break
                    if m in accepted and (m,s) not in pending and map_ready(m,s):
                        jobs[pool.submit(run,m,s,'full',True,False)]=('full',m,s);pending.add((m,s))
            time.sleep(2)
    print('COMPLETE',sorted(completed),flush=True)
if __name__=='__main__':main()

