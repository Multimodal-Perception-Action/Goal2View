import csv,json,gzip,math,statistics,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
r=Path(__file__).resolve().parent;e=r.parent;o=r/'results';o.mkdir(exist_ok=True)
f=json.loads((r/'freeze.json').read_bytes())
u={(x['dataset'],x['episode']):x for x in csv.DictReader((e/'independent-category-nav-v1/results/episodes.csv').open()) if x['method']=='ours'}
m={(x['dataset'],x['key']):x for x in csv.DictReader((e/'independent-mapg-bim-hov-v1/results/episodes.csv').open()) if x['method']=='mapg'}
def read(p):return json.loads(gzip.decompress(p.read_bytes()))
def csvout(name,rows):
    with (o/(name+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def summary(stage,only=None):
    records=[];aggregate={}
    for ds,keys in f[stage].items():
        if only and only!=ds:continue
        # Independent read-only trace loads on the shared filesystem; preserve frozen order.
        with ThreadPoolExecutor(max_workers=12) as pool:
            traces=pool.map(read,[r/'runs'/ds/(k+'.json.gz') for k in keys])
        for k,t in zip(keys,traces):
            old=u[ds,k];mapg=m[ds,k];a,b,c=int(old['success']),t['success'],int(mapg['success'])
            assert len(t['positions'])==len(t['actions'])+1 and len(t['actions'])<=500
            assert b==int(t['actions'][-1]=='stop' and t['final'] is not None and t['final']<.1)
            valid=bool(old['spl']) and math.isfinite(float(old['spl']))
            assert valid==(t['initial'] is not None and t['initial']>0)
            if valid:assert t['spl'] is not None and math.isfinite(t['spl'])
            records.append(dict(dataset=ds,key=k,category=t['category'],old=a,new=b,mapg=c,
                old_spl=float(old['spl']) if valid else None,new_spl=t['spl'] if valid else None,mapg_spl=float(mapg['spl']) if valid else None,
                old_m=float(old['length_m']),new_m=t['length_m'],mapg_m=float(mapg['length_m']),new_stop=t['stop'],old_stop=old['reason'],
                switched=bool(t['changes']),instance_switched=any(z['from_plan']['object_id']!=z['to_plan']['object_id'] for z in t['changes']),
                diagnosed=ds=='mp3d' and k in f['diagnose'],protected=ds=='mp3d' and k in f['protected']))
        g=[x for x in records if x['dataset']==ds]
        mean=lambda v:statistics.mean(v) if v else None
        jointly=[x for x in g if x['old'] and x['new']]
        s={'n':len(g),'valid_spl':sum(x['old_spl'] is not None for x in g),'changed':sum(x['switched'] for x in g),
           'changed_instance':sum(x['instance_switched'] for x in g),'won':sum(x['new']>x['old'] for x in g),'lost':sum(x['new']<x['old'] for x in g),
           'joint_n':len(jointly),'joint_old_m':mean([x['old_m'] for x in jointly]),'joint_new_m':mean([x['new_m'] for x in jointly]),
           'rescued_147':sum(x['new'] and x['diagnosed'] for x in g),'protected_172':sum(x['new'] and x['protected'] for x in g)}
        for col in ['old','new','mapg']:
            s[col]={'hits':sum(x[col] for x in g),'sr':mean([x[col] for x in g]),'spl':mean([x[col+'_spl'] for x in g if x[col+'_spl'] is not None])}
        aggregate[ds]=s
    prefix=stage+'-'+only if only else stage
    csvout(prefix+'-episodes',records)
    (o/(prefix+'.json')).write_text(json.dumps(aggregate,indent=2,allow_nan=False))
    return aggregate
def audit():
    rows=[]
    for k in f['diagnose']:
        t=read(r/'audit'/(k+'.json.gz'))
        row={a:y for a,y in t.items() if a not in ('ours','mapg','stop_position','mapg_stop_position')}
        for side in ('ours','mapg'):
            obs=t[side]
            row.update({side+'_'+a:y for a,y in obs.items() if a!='scoring_steps'})
            row[side+'_scoring_steps']=json.dumps(obs['scoring_steps'])
        rows.append(row)
    csvout('diagnosis147',rows)
    d={'reasons':dict(Counter(x['attribution'] for x in rows)),'same_instance':sum(x['same_instance'] for x in rows),
    'any_candidate':sum(x['category_has_scoring_candidate'] for x in rows),'ever_in_range':sum(x['ours_min_distance']<.1 for x in rows),
    'scoring_plans':sum(x['planned_point_distance'] is not None and x['planned_point_distance']<.1 for x in rows),
    'no_view_by_category':dict(Counter(x['category'] for x in rows if x['attribution']=='instance_without_official_view'))}
    (o/'diagnosis.json').write_text(json.dumps(d,indent=2));return d
if __name__=='__main__':print(audit() if sys.argv[1]=='audit' else summary(*sys.argv[1:]),flush=True)
