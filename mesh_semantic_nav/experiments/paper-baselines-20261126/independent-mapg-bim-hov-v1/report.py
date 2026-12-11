"""Align independent runs to the archived full dual map and compute building-paired differences."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
BASE=E/'independent-category-nav-v1/results'
METHODS=('mapg','bim','hovsg')
DATA=('hssd','mp3d')


def write_csv(path,rows):
    buff=StringIO()
    w=csv.DictWriter(buff,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp=path.with_suffix('.tmp');tmp.write_text(buff.getvalue());tmp.replace(path)


def main():
    for m in METHODS:
        assert (ROOT/'gates'/(m+'-full.json')).is_file(),m
    out=ROOT/'results';out.mkdir(exist_ok=True)
    with (BASE/'episodes.csv').open() as f:
        reference={(r['dataset'],r['episode']):r for r in csv.DictReader(f) if r['method']=='ours'}
    strict={}
    with (BASE/'method-stop-summary.csv').open() as f:
        for r in csv.DictReader(f):
            if r['method']=='ours':strict[r['dataset']]=r
    episodes=[];summaries=[];pairs=[];buildings=[]
    for d in DATA:
        items=sorted((key,r) for (ds,key),r in reference.items() if ds==d)
        for m in METHODS:
            groups=defaultdict(list);spls=[];only_ours=only_new=both=stop=moving=hits=0;ours_joint=[];new_joint=[];reasons=Counter()
            for key,base in items:
                name=ROOT/'episodes'/m/d/(key+'.json.gz');raw=name.read_bytes()
                r=json.loads(gzip.decompress(raw))
                assert r['category']==base['category'] and r['start']==json.loads(base['start'])
                ours=int(base['success']);new=r['success'];hits+=new;reason=r['reason'];reasons[reason]+=1
                stop+=r['actions'][-1]==0;moving+=r['length_m']>.15
                only_ours+=ours>new;only_new+=new>ours;both+=ours*new
                if ours and new:ours_joint.append(float(base['length_m']));new_joint.append(r['length_m'])
                valid=r['initial'] is not None and r['initial']>0
                if valid:spls.append(r['spl'])
                z=groups[key.split('/')[0]]
                z.append((1,new-ours,int(valid),r['spl']-float(base['spl']) if valid else 0))
                g=r['goal'] or {}
                episodes.append(dict(dataset=d,method=m,key=key,category=r['category'],instances=len(r['offers']),
                    selected=g.get('oid'),endpoint=g.get('point'),success=new,spl=r['spl'] if valid else None,
                    ours_success=ours,ours_spl=base['spl'] if valid else None,actions=len(r['actions']),did_stop=r['actions'][-1]==0,
                    reason=reason,length_m=r['length_m'],final_distance_m=r['final'],trajectory=str(name.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest()))
            totals=[]
            for scene,values in sorted(groups.items()):
                counts=np.sum(values,axis=0);totals.append(counts)
                buildings.append(dict(dataset=d,method=m,scene=scene,episodes=int(counts[0]),net_hits_vs_ours=int(counts[1]),
                                      valid_spl=int(counts[2]),delta_spl_sum=counts[3]))
            mat=np.asarray(totals);rng=np.random.default_rng(20261128)
            boot=mat[rng.integers(len(mat),size=(10000,len(mat)))].sum(axis=1)
            ci_sr=np.quantile(boot[:,1]/boot[:,0]*100,[.025,.975]).tolist()
            ci_spl=np.quantile(boot[:,3]/boot[:,2],[.025,.975]).tolist()
            summaries.append(dict(dataset=d,method=m,n=len(items),hits=hits,sr=hits/len(items),valid_spl=len(spls),
                                 spl=float(np.mean(spls)),issued_stop=stop,moving=moving,reasons=json.dumps(reasons,sort_keys=True)))
            pairs.append(dict(dataset=d,method=m,only_method=only_new,only_ours=only_ours,both=both,
                change_sr_pp=(only_new-only_ours)/len(items)*100,ci_sr_pp=ci_sr,change_spl=mat[:,3].sum()/mat[:,2].sum(),
                ci_spl=ci_spl,joint_method_length_m=float(np.mean(new_joint)) if both else None,joint_ours_length_m=float(np.mean(ours_joint)) if both else None))
        # Previously audited scores and HSSD's common finite denominator.
        with (BASE/'summary.csv').open() as f:
            orig=next(r for r in csv.DictReader(f) if r['dataset']==d and r['method']=='ours')
        summaries.append(dict(dataset=d,method='ours_archived',n=len(items),hits=sum(int(r['success']) for _,r in items),
             sr=sum(int(r['success']) for _,r in items)/len(items),valid_spl=int(strict[d]['valid_spl']),spl=float(orig['spl']),
             issued_stop='',moving='',reasons='archived original scoring'))
    write_csv(out/'episodes.csv',episodes);write_csv(out/'summary.csv',summaries)
    write_csv(out/'building-paired.csv',buildings);write_csv(out/'paired.csv',pairs)
    (out/'ours-strict-stop.json').write_text(json.dumps(strict,indent=2))
    print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
