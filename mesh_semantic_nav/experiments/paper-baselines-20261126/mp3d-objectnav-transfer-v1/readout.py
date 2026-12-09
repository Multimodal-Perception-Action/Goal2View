"""Report only persisted native scores; keep partially evaluated scenes visible."""
import csv,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent
F=json.loads((D/'frozen/freeze.json').read_bytes())
names=['dual','hovsg-matched','habitat-detour','clio','vlmaps','conceptgraphs','ovsg']
def report():
    rows=[]; summaries=[]
    out=D/'results';out.mkdir(exist_ok=True)
    for m in names:
        tasks={}
        for s,ids in F['full'].items():
            for p in (D/'runs'/m/s).glob('*.json'):
                row=json.loads(p.read_bytes())
                assert p.stem in ids and row['key']==s+'/'+p.stem
                tasks[row['key']]=row
        for phase in ['pilot','full']:
            keys=[s+'/'+i for s,ids in F[phase].items() for i in ids]
            data=[tasks[k] for k in keys if k in tasks]
            hits=sum(r['success'] for r in data);sp=[r['spl'] for r in data if r['spl'] is not None]
            a=dict(method=m,phase=phase,done=len(data),expected=len(keys),successes=hits,sr=hits/len(data) if data else None,spl=sum(sp)/len(sp) if sp else None)
            summaries.append(a)
        rows.extend(dict(method=m,key=k,goal=r['goal'],success=r['success'],spl=r['spl'],length_m=r['length_m'],steps=r['steps'],stop=r['stop']) for k,r in tasks.items())
    def table(name,items):
        tmp=out/(name+'.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)
        tmp.replace(out/(name+'.csv'))
    if rows:table('episodes',rows)
    table('summary',summaries)
    for x in summaries:
        if x['phase']=='pilot' or x['done']==x['expected']: print(x,flush=True)
    print('coverage',[(x['method'],x['done']) for x in summaries if x['phase']=='full'],flush=True)
if __name__=='__main__':report()

