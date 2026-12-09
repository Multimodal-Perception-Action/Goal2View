"""Freeze a balanced module workload before timing; no output-based selection."""
from pathlib import Path
from dataclasses import asdict
import argparse,json,copy,time
import numpy as np
from mesh_semantic_nav.bundle import MapBundle,file_hash
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.regions import RegionCompiler,dependencies
from mesh_semantic_nav.types import RobotProfile,GoalIntent

p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--robot',required=True);p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
b=MapBundle.load(a.bundle);robot=RobotProfile(**json.loads(Path(a.robot).read_text()))
ids=['tea_table','display_cabinet','door_leaf','guest_chair_1','guest_chair_2','guest_chair_3','waste_bin','water_container']
for eid in ids:b.entity(eid)
queries=[]
for i in range(20):queries.append({'group':'single','expression':{'op':'near','anchors':[ids[i%8]],'distance':[.55,.75,1.][i//8]}})
for i in range(20):
    first=copy.deepcopy(queries[i%10]['expression']);other=ids[(i+3)%8]
    second={'op':'near','anchors':[other],'distance':1.75} if i<10 else {'op':'right' if i%2 else 'front','anchors':[other],'distance':1.5,'frame':'world'}
    queries.append({'group':'composite','expression':{'op':'and','children':[first,second]}})
for entity in ['guest_chair_1','waste_bin']:
    related=[x for x in queries[:40] if entity in dependencies(x['expression'])]
    unrelated=[x for x in queries[:40] if entity not in dependencies(x['expression'])]
    for i in range(10):
        pool=related if i%2==0 else unrelated
        queries.append({'group':'update','update_relation':'related' if i%2==0 else 'unrelated','expression':copy.deepcopy(pool[(i//2)%len(pool)]['expression'])})
events={'40':{'entity':'guest_chair_1','translation':[.20,0.,0.]},'50':{'entity':'waste_bin','translation':[-.15,0.,0.]}}
for i,q in enumerate(queries):q.update(id=f'q{i:02d}',ordinal=i,grid_state=0 if i<40 else 1 if i<50 else 2,start_xy=[-1.65,-1.55])
manifest={'schema':1,'scope':'offline supplied-map revision benchmark; not sensor object-motion recognition or language GT',
    'map_hash':b.fingerprint,'robot':asdict(robot),'queries':queries,'events':events,'budgets_bytes':[262144,1048576],
    'seed':20261112,'method_order':'rotated across three repetitions','memory_scope':'all query caches, not immutable input Mesh/grid',
    'empty_targets':'retained; no post-selection based on reference or method success'}
(out/'queries.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
(out/'queries.sha256').write_text(file_hash(out/'queries.json'))
timings=[];reference=RegionCompiler(b,robot);masks=[];state=-1
for i,q in enumerate(queries):
    if str(i) in events:
        event=events[str(i)];transform=np.eye(4);transform[:3,3]=event['translation'];b.revise_entity(event['entity'],transform=transform)
        reference.invalidate([event['entity']])
    if state!=q['grid_state']:
        state=q['grid_state'];began=time.perf_counter();grid=build_grid(b,'0',robot,.05)
        timings.append({'state':state,'grid_build_s':time.perf_counter()-began,'map_hash':b.fingerprint})
        np.savez_compressed(out/f'grid-{state}.npz',supported=grid.supported,static_blocked=grid.static_blocked,
            dynamic_blocked=grid.dynamic_blocked,origin=grid.origin,resolution=grid.resolution,z=grid.z)
    region=reference.compile(GoalIntent('resolved',q['expression']),grid,grid.cell(q['start_xy']))
    masks.append(np.stack([region.semantic,region.standable,region.reachable]))
np.savez_compressed(out/'reference.npz',masks=np.stack(masks))
(out/'preparation.json').write_text(json.dumps({'grid_builds':timings,'semantic_nonempty':sum(m[0].any().item() for m in masks),
    'reachable_nonempty':sum(m[2].any().item() for m in masks),'reference_scope':'uncached compiler correctness reference, not semantic annotation',
    'grid_hashes':{f'grid-{s}.npz':file_hash(out/f'grid-{s}.npz') for s in range(3)},'reference_sha256':file_hash(out/'reference.npz')},indent=2))
print(json.dumps({'queries':len(queries),'groups':{'single':20,'composite':20,'update':20},'preparation':timings}),flush=True)
