"""Paired per-scene SR, SPL, and common-success path lengths; no new policy evaluation."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parent
def read(path):
    with path.open() as fs:return {r['key']:r for r in csv.DictReader(fs)}
def write(path,rows):
    with path.open('w',newline='') as out:
        wr=csv.DictWriter(out,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
def mean(x):return sum(x)/len(x) if x else None
def finite_spl(x):return float(x) if x and math.isfinite(float(x)) else None
def agg(pairs):
    da=[];db=[];sa=[];sb=[];n10=n01=n11=n00=0
    for a,b in pairs:
        ha,hb=int(a['success']),int(b['success'])
        if ha and hb:
            n11+=1;da.append(float(a['length_m']));db.append(float(b['length_m']))
        elif ha:n10+=1
        elif hb:n01+=1
        else:n00+=1
        xa,xb=finite_spl(a['spl']),finite_spl(b['spl'])
        if xa is not None and xb is not None:sa.append(xa);sb.append(xb)
    n=len(pairs)
    return dict(n=n,a_only=n10,b_only=n01,both_success=n11,both_fail=n00,
        sr_delta=(n10-n01)/n,spl_n=len(sa),spl_delta=mean([a-b for a,b in zip(sa,sb)]),
        common_success_a_path_m=mean(da),common_success_b_path_m=mean(db))
def bounds(v):
    v=sorted(x for x in v if x is not None)
    return [v[int(len(v)*p)] for p in (.025,.975)] if v else [None,None]
def compare(path_a,path_b,tag):
    a,b=read(path_a),read(path_b)
    if set(a)!=set(b):raise RuntimeError('Episode sets differ')
    scenes=defaultdict(list)
    for key in sorted(a):scenes[key.split('/')[0]].append((a[key],b[key]))
    out=[]
    for scene,rows in scenes.items():out.append(dict(scene=scene,**agg(rows)))
    summary=agg([pair for rows in scenes.values() for pair in rows])
    rng=random.Random(20261127)
    boot=[(r['n'],r['a_only']-r['b_only'],r['spl_n'],r['spl_n']*(r['spl_delta'] or 0.)) for r in out]
    sr=[];spl=[]
    for _ in range(5000):
        selected=rng.choices(boot,k=len(boot))
        n,delta,n_spl,sdelta=map(sum,zip(*selected));sr.append(delta/n);spl.append(sdelta/n_spl if n_spl else None)
    summary.update(sr_ci95=bounds(sr),spl_ci95=bounds(spl),buildings=len(scenes),paired='a minus b')
    write(ROOT/'readout'/(tag+'-scenes.csv'),out)
    (ROOT/'readout'/(tag+'-paired.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('pilot','full'));args=p.parse_args()
    for ds in ('hssd','mp3d'):
        for a,b in [('mteqa','visibility'),('partnr','visibility'),('partnr','mteqa')]:
            tags=[ds,a,b,args.phase]
            compare(ROOT/'readout'/('-'.join((ds,a,args.phase))+'.csv'),
                    ROOT/'readout'/('-'.join((ds,b,args.phase))+'.csv'),'-'.join(tags))

