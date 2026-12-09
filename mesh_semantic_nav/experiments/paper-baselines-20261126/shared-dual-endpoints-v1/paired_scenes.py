"""Paired task differences, with scene-cluster bootstrap intervals for two preselected contrasts."""
import csv
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent


def interval(sorted_values):
    n=len(sorted_values)
    return sorted_values[int(.025*n)],sorted_values[min(n-1,int(.975*n))]


def run(lane):
    base=HERE/lane
    with (base/'full-episodes.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    ours,other=('detour','hov') if lane=='highest' else ('rerank_conditional','mapg')
    all_scenes=[]
    intervals=[]
    for ds in ('hssd','mp3d'):
        a={r['key']:r for r in rows if r['ds']==ds and r['method']==ours}
        b={r['key']:r for r in rows if r['ds']==ds and r['method']==other}
        assert a.keys()==b.keys()
        groups=defaultdict(list)
        for key in sorted(a):
            groups[a[key]['scene']].append(key)
        stats=[]
        for scene,keys in groups.items():
            gains=sum(int(a[k]['success'])>int(b[k]['success']) for k in keys)
            losses=sum(int(a[k]['success'])<int(b[k]['success']) for k in keys)
            finite=[k for k in keys if a[k]['spl'] and b[k]['spl']]
            assert len(finite)==sum(bool(a[k]['spl']) for k in keys)==sum(bool(b[k]['spl']) for k in keys)
            delta=sum(float(a[k]['spl'])-float(b[k]['spl']) for k in finite)
            stats.append((gains-losses,len(keys),delta,len(finite)))
            all_scenes.append(dict(dataset=ds,scene=scene,ours=ours,other=other,n=len(keys),
                ours_only=gains,other_only=losses,spl_n=len(finite),spl_delta=delta/len(finite) if finite else ''))
        rng=random.Random(20261128)
        sr_boot=[]
        spl_boot=[]
        for _ in range(10000):
            sample=rng.choices(stats,k=len(stats))
            hits,n,spl,n_spl=map(sum,zip(*sample))
            sr_boot.append(hits/n)
            if n_spl:
                spl_boot.append(spl/n_spl)
        hi,n,sp,m=map(sum,zip(*stats))
        sl,su=interval(sorted(sr_boot))
        pl,pu=interval(sorted(spl_boot))
        intervals.append(dict(dataset=ds,scene_n=len(stats),ours=ours,other=other,
            sr_delta=hi/n,sr_low=sl,sr_high=su,spl_delta=sp/m,spl_low=pl,spl_high=pu))
    for name,table in [('full-scene-pairs',all_scenes),('full-paired-intervals',intervals)]:
        with (base/(name+'.csv')).open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)

if __name__=='__main__':
    run(sys.argv[1])
