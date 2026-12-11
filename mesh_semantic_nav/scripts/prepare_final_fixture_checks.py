"""Independent analytic region truth and budget-only two-floor validation inputs.

The analytic truth uses fixture dimensions directly, never predicted region masks.
It is deliberately NOT labelled as human ground truth for the real Blender scene.
"""
from pathlib import Path
import json,math,subprocess,os
from dataclasses import asdict
import numpy as np
from mesh_semantic_nav.fixtures import room
from mesh_semantic_nav.usd_export import export_usd
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.types import RobotProfile
from mesh_semantic_nav.geometry import build_grid,GeometryStore
from mesh_semantic_nav.compression import compress_building
r=Path(__file__).resolve().parents[2];out=r/'artifacts/final-fixture-inputs';out.mkdir(exist_ok=False)
b=room();b.save(out/'room-map');export_usd(b,out/'room.usdc')
outer=[]
for (x,y),start in [((.9,.4),0),((-.9,.4),90),((-.9,-.4),180),((.9,-.4),270)]:
    for deg in np.linspace(start,start+90,181):outer.append([x+.75*math.cos(math.radians(deg)),y+.75*math.sin(math.radians(deg))])
outer.append(outer[0])
truth={'id':'analytic_room_table_near_075','provenance':'independent_analytic_fixture',
    'geometry':{'type':'Polygon','coordinates':[outer,[[-.9,-.4],[-.9,.4],[.9,.4],[.9,-.4],[-.9,-.4]]]},
    'construction':'Closed-form rounded rectangle from independent fixture constants; excludes table footprint.'}
case={'id':'analytic_near_physical','class':'static_language','start':[-2,-2,0,0],
    'gold_intent':{'status':'resolved','expression':{'op':'near','anchors':['table'],'distance':.75}},
    'independent_annotation':truth}
(out/'room-cases.json').write_text(json.dumps({'tasks':[case]}))
agent=json.loads((r/'api/agent_acceptance_final_v6.json').read_text())
if agent.get('status')!='resolved':raise ValueError('Real Agent acceptance is not resolved; no substitute goal')
(out/'scene1-agent-cases.json').write_text(json.dumps({'tasks':[{'id':'real_agent_v6_goal','class':'static_language',
    'start':[-1.65,-1.55,0,.01],'gold_intent':agent['intent'],'model_cache_source':'agent_acceptance_final_v6'}]}))
prior=r/'artifacts/jetbot-multifloor-final-v4';b=MapBundle.load(prior/'map');original_hash=b.fingerprint
robot=RobotProfile(**json.loads((prior/'robot_profile.json').read_text()))
for path in (prior/'capabilities').glob('*.json'):
    record=json.loads(path.read_text())
    if record['map_hash']!=original_hash:raise ValueError('Capability map hash mismatch')
    if record['verified']:next(c for c in b.connections if c.id==record['connection']['id']).verified=True
grids={f.id:build_grid(b,f.id,robot,.05) for f in b.floors};geometry=GeometryStore(b)
metadata={'source_map_hash':original_hash,'catalog':b.catalog,'profile':asdict(robot),
    'geometry':{e.id:geometry.footprint(e.id).wkb_hex for e in b.entities},'connections':[asdict(c) for c in b.connections]}
stats=[]
for ratio in [1.,.5,.25,.125]:
    data,row=compress_building(grids,metadata,ratio,'geometry');row['ratio']=ratio;stats.append(row)
    if data:(out/f'building-{ratio}.msb').write_bytes(data)
(out/'building-budgets.json').write_text(json.dumps(stats,indent=2))
(out/'building-intent.json').write_text(json.dumps({'status':'resolved','expression':{'op':'near','anchors':['desk'],'floor':'1'}}))
print(json.dumps({'prepared':str(out),'building_budgets':stats}))
