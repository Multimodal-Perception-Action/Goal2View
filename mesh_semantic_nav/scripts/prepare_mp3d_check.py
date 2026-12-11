"""Audit a real MP3D multi-floor import and prepare one physical migration case.

No stairs/elevator are invented or certified from annotations alone.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.types import RobotProfile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.planning import astar
from mesh_semantic_nav.usd_export import export_usd
p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--profile',required=True);p.add_argument('--output',required=True)
a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
b=MapBundle.load(a.bundle);robot=RobotProfile(**json.loads(Path(a.profile).read_text()));started=time.perf_counter()
report={'map_hash':b.fingerprint,'floors':[],'stairs':[e.id for e in b.entities if 'stair' in e.label],
        'verified_cross_floor_connections':len([c for c in b.connections if c.verified]),'invented_entities':False}
cases=[]
for floor in b.floors:
    g=build_grid(b,floor.id,robot,.1);labels,n=label(g.free);sizes=np.bincount(labels.ravel());sizes[0]=0
    report['floors'].append({'id':floor.id,'z':floor.z,'free_cells':int(g.free.sum()),'components':int(n),'max_component':int(sizes.max())})
    if n and not cases:
        cells=np.argwhere(labels==sizes.argmax());center=cells[len(cells)//2]
        distances=np.linalg.norm(cells-center,axis=1)*g.resolution
        candidates=cells[(distances>1.)&(distances<1.5)]
        for target in candidates[::max(1,len(candidates)//12)]:
            path=astar(g.free,tuple(center),tuple(target))
            if path:
                cases.append({'id':'mp3d_floor_'+floor.id,'class':'migration_coordinate','floor':floor.id,
                    'start':[*g.xy(center),0.,floor.z],'goal':list(g.xy(target)),
                    'feasibility_verified':False,'source':'static_map_generated_candidate_pending_physics'})
                break
    (out/'audit.json').write_text(json.dumps(report,indent=2))
(out/'cases.json').write_text(json.dumps({'tasks':cases},indent=2))
if cases:export_usd(b,out/'scene.usdc')
report['wall_s']=time.perf_counter()-started;report['physical_case_count']=len(cases)
(out/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
