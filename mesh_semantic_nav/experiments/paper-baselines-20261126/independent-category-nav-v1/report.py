"""Verify episode pairing against the archived highest system; produce the portable release."""
import csv
import gzip
import hashlib
import json
import math
import random
import statistics
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from campaign import METHODS, DATA, ROOT, E, keys, read

OLD=E/'category-all-standpoints-v1'
def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def main():
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    for m in METHODS:
        assert (ROOT/'gates'/(m+'-full.json')).exists()
    entries=[]
    heads=json.loads((ROOT/'terminal-starts.json').read_bytes())
    arrivals=Counter()
    def load_row(args):
        ds,key=args
        with gzip.open(OLD/'fast/episodes'/ds/(key+'.json.gz')) as f:
            raw=json.load(f)
        base={k:raw[k] for k in ('key','category','initial','start','instances')}
        base['methods']={'ours':raw['methods']['ours']}
        return key,base,{m:read(m,ds,key) for m in METHODS}
    readers=ThreadPoolExecutor(max_workers=8)
    for d in DATA:
        for k,old,external in readers.map(load_row,((d,k) for k in keys(d,'full'))):
            for m in (*METHODS,'ours'):
                if m=='ours':
                    t=old['methods'][m]
                    first=t['plans'][0] if t['plans'] else {}
                    oid=first.get('object_id')
                    num=old['instances']
                    goal=first.get('endpoint')
                else:
                    t=external[m]
                    assert (t['key'],t['category'],t['initial'],t['start'])==(k,old['category'],old['initial'],old['start'])
                    oid=t['goal']['oid'] if t['goal'] else None
                    goal=t['goal']['point'] if t['goal'] else None
                    num=len(t['offers'])
                    if t['reason']=='method_arrived':
                        initial_xyz,yaw=heads[d]['poses'][k];angle_step=heads[d]['step_angle']
                        assert math.dist(initial_xyz,t['start'])<.01
                        actual=t['positions'][-1]
                        if m=='partnr':
                            assert math.hypot(actual[0]-goal[0],actual[2]-goal[2])<.200001
                            center=t['goal']['center']
                            desired=math.atan2(center[2]-actual[2],center[0]-actual[0]);tol=.45
                        else:
                            assert math.dist(actual,goal)<.100001
                            desired=t['goal']['yaw'];tol=angle_step/2
                        if desired is not None:
                            dz=yaw+(t['actions'].count(3)-t['actions'].count(2))*angle_step-desired
                            assert abs(math.atan2(math.sin(dz),math.cos(dz)))<=tol+.0002,(k,m,dz)
                        arrivals[d+'/'+m]+=1
                a=t['actions']
                coords=t['positions']
                assert len(coords)==len(a)+1 and coords[0]==old['start']
                valid=old['initial'] is not None and old['initial']>0 and math.isfinite(old['initial'])
                length=sum(math.dist(x,y) for x,y in zip(coords,coords[1:]))
                assert abs(length-t['length_m'])<1e-4
                if valid:
                    assert abs(t['spl']-t['success']*old['initial']/max(old['initial'],length))<.0001
                assert t['success']==int(a[-1]==0 and t['final'] is not None and t['final']<.1)
                entries.append(dict(dataset=d,scene=k.split('/')[0],episode=k,category=old['category'],method=m,
                                    success=t['success'],spl=t['spl'] if valid else None,length_m=length,actions=len(a),
                                    reason=t['reason'] or 'step_limit',instance=oid,instances=num,endpoint=json.dumps(goal),
                                    start=json.dumps(old['start']),end=json.dumps(coords[-1]),final_distance=t['final']))
    readers.shutdown()
    write_csv(out/'episodes.csv',entries)
    summary=[];pairs=[];buildings=[]
    for d in DATA:
        dr=[r for r in entries if r['dataset']==d]
        our={r['episode']:r for r in dr if r['method']=='ours'}
        for m in (*METHODS,'ours'):
            rs=[r for r in dr if r['method']==m]
            vals=[r['spl'] for r in rs if r['spl'] is not None]
            summary.append(dict(dataset=d,method=m,n=len(rs),hits=sum(r['success'] for r in rs),
                                sr=statistics.mean(r['success'] for r in rs),spl=statistics.mean(vals),spl_n=len(vals),
                                method_arrived=sum(r['reason']=='method_arrived' for r in rs),
                                hits_after_method_arrived=sum(r['success'] for r in rs if r['reason']=='method_arrived'),
                                hits_after_follower_end=sum(r['success'] for r in rs if r['reason']=='follower_end'),
                                hits_after_follower_failed=sum(r['success'] for r in rs if r['reason']=='follower_failed'),
                                hits_after_no_proposal=sum(r['success'] for r in rs if r['reason']=='no_proposal'),
                                no_proposal=sum(r['reason']=='no_proposal' for r in rs),
                                follower_failed=sum(r['reason']=='follower_failed' for r in rs),
                                follower_end=sum(r['reason']=='follower_end' for r in rs),
                                step_limit=sum(r['reason']=='step_limit' for r in rs)))
            for sc in sorted(set(r['scene'] for r in rs)):
                sr=[r for r in rs if r['scene']==sc]
                vv=[r['spl'] for r in sr if r['spl'] is not None]
                buildings.append(dict(dataset=d,method=m,scene=sc,n=len(sr),hits=sum(r['success'] for r in sr),
                                      spl=statistics.mean(vv) if vv else None,spl_n=len(vv)))
            if m=='ours':continue
            counts=Counter((our[r['episode']]['success'],r['success']) for r in rs)
            # Resample buildings together, preserving task pairing and SPL eligibility.
            clusters=defaultdict(lambda:[0,0,0.,0])
            for r in rs:
                other=our[r['episode']]
                sums=clusters[r['scene']]
                sums[0]+=r['success']-other['success']
                sums[1]+=1
                if r['spl'] is not None:
                    sums[2]+=r['spl']-other['spl']
                    sums[3]+=1
            units=list(clusters.values());rng=random.Random(16128)
            sr_draws=[];spl_draws=[]
            for _ in range(10000):
                draw=rng.choices(units,k=len(units))
                s,n,p,v=map(sum,zip(*draw))
                sr_draws.append(100*s/n)
                if v:spl_draws.append(p/v)
            sr_draws.sort();spl_draws.sort()
            def interval(draws):
                return [draws[round((len(draws)-1)*q)] for q in (.025,.975)]
            sr_lo,sr_hi=interval(sr_draws);spl_lo,spl_hi=interval(spl_draws)
            pairs.append(dict(dataset=d,method=m,ours_only=counts[(1,0)],external_only=counts[(0,1)],
                              both=counts[(1,1)],neither=counts[(0,0)],external_minus_ours_sr_pp_ci_low=sr_lo,
                              sr_pp_ci_high=sr_hi,external_minus_ours_spl_ci_low=spl_lo,spl_ci_high=spl_hi))
    write_csv(out/'summary.csv',summary)
    write_csv(out/'paired.csv',pairs)
    write_csv(out/'scenes.csv',buildings)
    (out/'validation.json').write_text(json.dumps(dict(paired_rows=len(entries),datasets=DATA,methods=METHODS,terminal_pose_audits=arrivals,
        source_sha256=hashlib.sha256((OLD/'results/full-episodes.csv').read_bytes()).hexdigest(),
        protocol={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in ROOT.glob('*.py')}),indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
