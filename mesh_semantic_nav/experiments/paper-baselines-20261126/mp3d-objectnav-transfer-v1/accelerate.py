"""Accelerate full validation after exact action/pose/metric agreement on both pilot scenes."""
from pathlib import Path
import concurrent.futures as cf,gzip,os,subprocess,time,json
D=Path(__file__).resolve().parent
F=json.loads((D/'frozen/freeze.json').read_bytes())
METHODS=['dual','hovsg-matched','habitat-detour','conceptgraphs','ovsg','vlmaps','clio']
def run(m,phase,s,audit):
    with (D/'logs'/f'parallel-{m}-{phase}-{s}.log').open('a') as log:
        env=dict(os.environ,MP3D_FAST='1',MP3D_AUDIT=str(int(audit)))
        subprocess.run(['bash','stage.sh','episode_eval.py',m,phase,s],cwd=D,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
def check(m):
    for s,ids in F['pilot'].items():
        run(m,'pilot',s,True)
        for i in ids:
            path=Path(m)/s/(i+'.json')
            a=json.loads((D/'runs'/path).read_bytes());b=json.loads((D/'audit-runs'/path).read_bytes())
            for field in ['key','goal','success','spl','initial','final','actions','positions','plans','stop','length_m']:
                if a[field]!=b[field]:raise AssertionError((m,s,i,field))
    print('Exact twelve-episode rendering and shortest-path parity:',m,flush=True)
def ready(m):
    return all((D/'runs'/m/s/(i+'.json')).exists() for s,ii in F['pilot'].items() for i in ii)
def map_exists(m,s):
    if m=='clio':return (D/'clio-out/semantic_maps'/(s+'.json')).is_file()
    return True
def main():
    tested=set();started=set();errors=[];passed=set()
    with cf.ThreadPoolExecutor(max_workers=10) as pool:
        futures={}
        while len(started)<len(METHODS)*(len(F['full'])-1) or futures:
            for f in list(futures):
                if not f.done():continue
                kind,m,s=futures.pop(f)
                try:f.result()
                except Exception as e:
                    print('FAILED',kind,m,s,repr(e),flush=True);errors.append((kind,m,s));continue
                if kind=='check':passed.add(m)
            for m in METHODS:
                if m not in tested and ready(m):
                    futures[pool.submit(check,m)]=('check',m,'');tested.add(m)
            # Already running first full scene with the original renderer.
            for s in reversed(sorted(F['full'])[1:]):
                for m in METHODS:
                    if m not in passed or (m,s) in started or not map_exists(m,s):continue
                    if len(futures)>=10:break
                    futures[pool.submit(run,m,'full',s,False)]=('full',m,s);started.add((m,s))
            if any(kind=='check' for kind,m,s in errors):raise RuntimeError(errors)
            time.sleep(3)
    if errors:raise RuntimeError(errors)
if __name__=='__main__':main()

