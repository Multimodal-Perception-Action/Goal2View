"""Freeze 24 static + 32 dynamic specifications before either method runs.

Geometric design checks are explicitly relative to predicted goal masks, NOT
independent human semantic ground truth. Event scripts are simulator-only.
"""
from pathlib import Path
import argparse,json,copy,hashlib
import numpy as np
import shapely
from shapely.geometry import box,Point
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.types import RobotProfile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.language import intent_from_record
from mesh_semantic_nav.planning import multi_source_goals

p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--profile',required=True)
p.add_argument('--tasks',required=True);p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
b=MapBundle.load(a.bundle);robot=RobotProfile(**json.loads(Path(a.profile).read_text()));g=build_grid(b,'0',robot,.05)
original=json.loads(Path(a.tasks).read_text())['tasks'];static=[]
for old in original:
    if old['class']=='static_language' and int(old['id'].rsplit('_',1)[1])<2:
        c=copy.deepcopy(old);c.update(condition='static',floor='0',seconds=60.,seed=0,
            annotation_id='_'.join(old['id'].split('_')[:2]),feasibility_verified=False)
        static.append(c)
assert len(static)==24
x,y=g.centers();points=shapely.points(x,y);inflation=robot.radius+robot.margin+g.resolution/np.sqrt(2)
compiler=RegionCompiler(b,robot)

def blocker(center,size):
    cx,cy=map(float,center);sx,sy=map(float,size)
    return {'position':[cx,cy,g.z+.17],'size':[sx,sy,.34]}

def blocked_mask(obstacle):
    cx,cy=obstacle['position'][:2];sx,sy=obstacle['size'][:2]
    return shapely.intersects(box(cx-sx/2,cy-sy/2,cx+sx/2,cy+sy/2).buffer(inflation),points)

def event(obstacle,action='appear',time=.8):return dict(time=time,id='test_obstacle',action=action,**obstacle)

ranked=[]
for case in static:
    region=compiler.compile(intent_from_record(case['gold_intent'],b),g,g.cell(case['start']))
    goal,path,_=multi_source_goals(g.free,region.standable,g.cell(case['start']))
    distance=sum(np.linalg.norm(np.subtract(v,u))*g.resolution for u,v in zip(path,path[1:]))
    if path and distance>1.2:ranked.append((distance,case,region,goal,path))
ranked.sort(key=lambda x:(-x[0],x[1]['id']))
dynamic=[];design=[];used=set()
for distance,case,region,goal,path in ranked:
    aid=case['annotation_id']
    if aid in used:continue
    start=g.cell(case['start'])
    rr,cc=np.where(region.standable)
    xmin,xmax=float(x[rr,cc].min()-.03),float(x[rr,cc].max()+.03)
    ymin,ymax=float(y[rr,cc].min()-.03),float(y[rr,cc].max()+.03)
    cover=blocker([(xmin+xmax)/2,(ymin+ymax)/2],[xmax-xmin,ymax-ymin])
    # Reject event designs that could spawn on the moving robot near its start.
    def spawn_clear(obstacle):
        cx,cy=obstacle['position'][:2];sx,sy=obstacle['size'][:2]
        return box(cx-sx/2,cy-sy/2,cx+sx/2,cy+sy/2).distance(Point(*case['start'][:2]))>inflation+.25
    if not spawn_clear(cover):continue
    covermask=blocked_mask(cover)
    if np.any(region.standable & ~covermask):continue
    goal_obstacle=None
    for size in [.16,.12,.08]:
        candidate=blocker(g.xy(goal),[size,size]);mask=blocked_mask(candidate)
        alt,altpath,_=multi_source_goals(g.free & ~mask,region.standable & ~mask,start)
        if spawn_clear(candidate) and altpath and alt!=goal:goal_obstacle=candidate;break
    if goal_obstacle is None:continue
    detour=None
    for fraction in [.5,.6,.4,.7]:
        center=g.xy(path[int((len(path)-1)*fraction)])
        for size in [.24,.16,.10]:
            candidate=blocker(center,[size,size]);mask=blocked_mask(candidate)
            alt,altpath,_=multi_source_goals(g.free & ~mask,region.standable & ~mask,start)
            if spawn_clear(candidate) and altpath and any(mask[cell] for cell in path):detour=candidate;break
        if detour:break
    if detour is None:continue
    used.add(aid)
    for kind,obstacle in [('route_detour',detour),('terminal_reselection',goal_obstacle),('appear_remove',detour),('all_predicted_goals_blocked',cover)]:
        c=copy.deepcopy(case);c.update(id=f'dynamic_{len(used)-1:02d}_{kind}',**{'class':'dynamic_language'},condition=kind)
        c['events']=[event(obstacle)]
        if kind=='appear_remove':c['events'].append(event(obstacle,'remove',6.))
        c['design_reference']={'scope':'nominal_geometry_and_predicted_goal_only_not_human_GT',
            'base_task':case['id'],'static_path_m':distance,'initial_goal':list(goal),
            'nominal_recoverable':kind!='all_predicted_goals_blocked','spawn_time_s':.8}
        dynamic.append(c)
    design.append({'base_task':case['id'],'annotation_id':aid,'path_m':distance})
    if len(used)==8:break
if len(dynamic)!=32:raise RuntimeError(f'Only {len(dynamic)} valid designed conditions; do not silently duplicate tasks')
manifest={'schema':2,'scoring_protocol':2,'map_hash':b.fingerprint,'robot_hash':robot.fingerprint,
    'counts':{'static':24,'dynamic':32},'semantic_GT':'pending_independent_user_review',
    'selection':'fixed longest feasible route per distinct intent; both methods receive identical files',
    'event_information_boundary':'simulator_only; navigation receives current scans',
    'tasks':static+dynamic}
encoded=json.dumps(manifest,ensure_ascii=False,indent=2)
(out/'tasks-56.json').write_text(encoded,encoding='utf-8')
(out/'design.json').write_text(json.dumps(design,indent=2))
(out/'tasks.sha256').write_text(hashlib.sha256(encoded.encode()).hexdigest()+'  tasks-56.json\n')
smoke=[static[0],static[16],dynamic[0],dynamic[1],dynamic[3]]
(out/'smoke.json').write_text(json.dumps(dict(manifest,tasks=smoke,counts={'smoke':5}),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'counts':manifest['counts'],'dynamic_intents':design,'file':str(out/'tasks-56.json')},ensure_ascii=False))
