"""Export all existing DualStance/MAPG joint-success lengths; no new scoring."""
import csv,gzip,hashlib,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
E=Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
manifest=json.loads((ROOT/'full-manifest.json').read_text())
rows=[];summary={}
for dataset in ['hssd','mp3d']:
    hits=[0,0];pairs=[]
    for scene,ids in manifest['tasks'][dataset].items():
        for ident in ids:
            paths=[E/'final-stop-height-v1/runs/no_stop_check'/dataset/scene/(ident+'.json.gz'),
                   E/'independent-mapg-bim-hov-v1/episodes/mapg'/dataset/scene/(ident+'.json.gz')]
            raw=[p.read_bytes() for p in paths];rs=[json.loads(gzip.decompress(r)) for r in raw]
            for k,r in enumerate(rs):hits[k]+=r['success']
            if not all(r['success'] for r in rs):continue
            assert rs[0]['category']==rs[1]['category'] and math.dist(rs[0]['positions'][0],rs[1]['positions'][0])<1e-5
            lengths=[sum(math.dist(a,b) for a,b in zip(r['positions'],r['positions'][1:])) for r in rs]
            assert all(abs(length-r.get('length_m',r.get('length')))<1e-4 for length,r in zip(lengths,rs))
            row=dict(dataset=dataset,scene=scene,episode=ident,dualstance_m=lengths[0],mapg_m=lengths[1],
                     dualstance_trace_sha256=hashlib.sha256(raw[0]).hexdigest(),mapg_trace_sha256=hashlib.sha256(raw[1]).hexdigest())
            rows.append(row);pairs.append(row)
    assert hits==([1159,1019] if dataset=='hssd' else [1947,1940])
    assert len(pairs)==(1003 if dataset=='hssd' else 1775)
    summary[dataset]=dict(n=len(pairs),dualstance_mean_m=statistics.mean(r['dualstance_m'] for r in pairs),
                         mapg_mean_m=statistics.mean(r['mapg_m'] for r in pairs))
with (ROOT/'joint-paths.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(ROOT/'joint-paths-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('JOINT_PATHS_VERIFIED',json.dumps(summary),flush=True)
