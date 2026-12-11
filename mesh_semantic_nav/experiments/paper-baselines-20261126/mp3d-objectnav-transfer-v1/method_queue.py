"""A method enters full validation after all its paired pilot traces pass."""
import json, os, subprocess, sys, time, concurrent.futures
from pathlib import Path
D=Path(__file__).resolve().parent
F=json.loads((D/'frozen/freeze.json').read_bytes())
def waitmap(m,s):
    if m in ['dual','hovsg','hovsg-matched','habitat-detour']:p=D/'maps/known'/(s+'.json')
    elif m=='clio':p=D/'clio-out/semantic_maps'/(s+'.json')
    else:p=D/'maps'/m/(s+'.json')
    for _ in range(3600):
        if p.is_file():return
        time.sleep(2)
    raise FileNotFoundError(p)
def run(m):
    def scene(phase,s):
        waitmap(m,s)
        with (D/'logs'/f'{m}-{phase}-{s}.log').open('a') as log:
            subprocess.run(['bash','stage.sh','episode_eval.py',m,phase,s],cwd=D,stdout=log,stderr=subprocess.STDOUT,check=True)
    for phase in ['pilot','full']:
        for s in F[phase]:scene(phase,s)
        rows=[json.loads((D/'runs'/m/s/(i+'.json')).read_bytes()) for s,ids in F[phase].items() for i in ids]
        assert all(x['actions'] and len(x['positions'])==1+len(x['actions']) and x['spl'] is not None for x in rows)
        print('GATE',m,phase,len(rows),round(sum(x['success'] for x in rows)/len(rows),4),round(sum(x['spl'] for x in rows)/len(rows),4),flush=True)
if __name__=='__main__':run(sys.argv[1])

