import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
def summarize(stage):
    spec=json.loads((ROOT/'protocol.json').read_bytes())
    out=ROOT/'results';out.mkdir(exist_ok=True)
    rows=[];summary={};effects={}
    for ds,cohort in spec['tasks'].items():
        keys=[s+'/'+i for s,ids in cohort[stage].items() for i in ids]
        assert len(keys)==len(set(keys))==(12 if stage=='pilot' else {'hssd':1248,'mp3d':2195}[ds])
        groups={a:[] for a in spec['arms']};scenes=[]; summary[ds]={};effects[ds]={}
        for key in keys:
            scenes.append(key.split('/')[0])
            records=[]
            for a in groups:
                p=ROOT/'runs'/a/ds/(key+'.json.gz')
                with gzip.open(p) as f:r=json.load(f)
                assert (r['key'],r['arm'],r['dataset'],r['protocol'])==(key,a,ds,spec['hash'])
                hit,spl=r['success'],r['spl']
                groups[a].append((hit,np.nan if spl is None else spl))
                rows.append({k:r[k] for k in ('dataset','key','arm','category','initial','pool','candidates_all','candidates_used','stop_checks','below_gate','success','spl','final','length','reason')})
                records.append(r)
            assert all((r['initial'],r['pool'],r['positions'][0])==(records[0]['initial'],records[0]['pool'],records[0]['positions'][0]) for r in records)
        scenes=np.array(scenes)
        for a,x in groups.items():
            x=groups[a]=np.array(x)
            n=len(x);valid=int(np.isfinite(x[:,1]).sum())
            if stage=='full':assert valid=={'hssd':1217,'mp3d':2195}[ds]
            summary[ds][a]=dict(n=n,hits=int(x[:,0].sum()),sr=float(100*x[:,0].mean()),n_spl=valid,spl=float(np.nanmean(x[:,1])))
        for a in ('no_stop_check','start_height'):
            delta=groups['full']-groups[a]
            assert np.array_equal(np.isfinite(groups['full']),np.isfinite(groups[a]))
            rec=dict(gains=int((delta[:,0]>0).sum()),losses=int((delta[:,0]<0).sum()),sr_pp=float(100*np.mean(delta[:,0])),
                     spl_delta=float(np.nanmean(delta[:,1])))
            if stage=='full':
                names=sorted(set(scenes))
                sums=np.array([np.nansum(delta[scenes==s],axis=0) for s in names])
                counts=np.array([np.isfinite(delta[scenes==s]).sum(axis=0) for s in names])
                idx=np.random.default_rng(20261129).integers(len(names),size=(10000,len(names)))
                boot=sums[idx].sum(axis=1)/counts[idx].sum(axis=1)
                rec['sr_pp_95']=list(100*np.quantile(boot[:,0],[.025,.975]))
                rec['spl_95']=list(np.quantile(boot[:,1],[.025,.975]))
            effects[ds][a]=rec
    with (out/(stage+'-paired.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    doc=dict(protocol=spec['hash'],scores=summary,full_minus_ablation=effects)
    (out/(stage+'.json')).write_text(json.dumps(doc,indent=2,allow_nan=False))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':summarize(sys.argv[1])
