"""Scorer-only raw Mesh distance audit; never changes frozen scores or labels.

No RegionCompiler or GeometryStore. Checks every normally arrived near task,
including passing cases, to avoid inspecting only selected boundary failures.
"""
from pathlib import Path
import argparse, json, math
import numpy as np
import shapely
from shapely.geometry import Point, shape
from mesh_semantic_nav.bundle import MapBundle

p=argparse.ArgumentParser()
p.add_argument('--bundle',required=True);p.add_argument('--run',required=True)
p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output)
if out.exists():raise FileExistsError(out)
b=MapBundle.load(a.bundle);run=Path(a.run)
rows=json.loads((run/'results.json').read_text());geometry={};audits=[]
for row in rows:
    case=json.loads((run/row['task_id']/'config.json').read_text())
    expr=case.get('gold_intent',{}).get('expression',{})
    if expr.get('op')!='near' or row['status']!='arrived':continue
    anchor=expr['anchors'][0]
    if anchor not in geometry:
        tri=b.triangles_for(anchor)[:,:,:2]
        cross=(tri[:,1,0]-tri[:,0,0])*(tri[:,2,1]-tri[:,0,1])-(tri[:,1,1]-tri[:,0,1])*(tri[:,2,0]-tri[:,0,0])
        pieces=shapely.polygons(tri[np.abs(cross)>1e-10])
        geometry[anchor]=shapely.union_all([shapely.union_all(pieces[i:i+2048]) for i in range(0,len(pieces),2048)])
    point=Point(*row['endpoint_score']['endpoint_xyz'][:2]);reference=geometry[anchor]
    distance=float(expr.get('distance',.75));polygon=shape(case['scoring_annotation']['geometry'])
    measured=point.distance(reference)
    audits.append({'task':row['task_id'],'frozen_physical_success':row['endpoint_score']['physical_success'],
        'distance_to_raw_mesh_footprint_m':measured,'analytic_near_relation_only':bool(measured<=distance and not reference.covers(point)),
        'outside_polygon_m':point.distance(polygon),'near_threshold_m':distance,
        'polygon_quad_segs':64,'arc_sagitta_bound_m':distance*(1-math.cos(math.pi/(4*64)))})
record={'scope':'post-hoc independent near-distance diagnosis only; does not replace frozen physical scores',
        'source_run':str(run),'map_hash':b.fingerprint,'checked':len(audits),'cases':audits}
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(record,indent=2))
print(json.dumps({'checked':len(audits),'analytic_near_failures':sum(not x['analytic_near_relation_only'] for x in audits),
                  'frozen_failed':sum(not x['frozen_physical_success'] for x in audits)}))
