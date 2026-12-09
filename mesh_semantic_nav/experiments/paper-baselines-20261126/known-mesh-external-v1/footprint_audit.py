"""Check planned endpoints against the existing 0.75 m near-object predicate."""
import csv,json
from pathlib import Path
from collections import defaultdict
from itertools import groupby
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
with (ROOT/"readout/by-episode.csv").open() as f:rows=list(csv.DictReader(f))
stats=defaultdict(list)
for (ds,scene),entries in groupby(rows,lambda r:(r["dataset"],r["scene"])):
    maps=E/("dual_map/full_semantic_maps_v1" if ds=="hssd" else "mp3d-objectnav-transfer-v1/maps/known")
    meta=json.loads((maps/(scene+".json")).read_bytes())
    entities={str(i["node_id"]):i for i in meta["entities"]}
    res=meta["resolution"]
    trees={}
    with np.load(maps/(scene+".npz")) as masks:
        for r in entries:
            oid=r["instance"]
            if not oid:continue
            if oid not in trees:
                z,x=np.where(masks[oid])
                trees[oid]=cKDTree(np.column_stack((x,z)))
            offsets=np.asarray(entities[oid]["origin_xz"])
            for m in ("ok_robot","bim_view","mapg_near","dual_view"):
                pos=json.loads(r[m+"_endpoint"])
                if pos is None:continue
                uv=np.rint(np.asarray(pos)[[0,2]]/res-offsets)
                dist=float(trees[oid].query(uv)[0]*res)
                stats[(ds,m)].append((dist,int(r[m+"_success"])))
summary=[]
for (ds,m),stats_m in stats.items():
    dist,hit=np.asarray(stats_m).T
    summary.append(dict(dataset=ds,method=m,endpoints=len(dist),median_horizontal_footprint_m=float(np.median(dist)),
                        further_than_75cm=int((dist>.75+1e-7).sum()),
                        successes_when_further=int(hit[dist>.75+1e-7].sum())))
out=ROOT/"readout/footprint-audit.csv"
with out.open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
print(json.dumps(summary))
