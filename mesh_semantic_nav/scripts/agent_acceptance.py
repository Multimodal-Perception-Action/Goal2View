"""Real bounded tool-Agent acceptance, using the same authorized $5 ledger."""
from pathlib import Path
import argparse,json,os,time
from dataclasses import asdict
p=argparse.ArgumentParser();p.add_argument('--profile',required=True);p.add_argument('--output',required=True)
a=p.parse_args();R=Path('/amax/lijingxuan/glmap-runtime/mesh-semantic-nav-20261112')
for line in Path('/storage/users/lijingxuan/code/hsgm_reproduction/.env').read_text().splitlines():
    if '=' in line and not line.lstrip().startswith('#'):
        key,value=line.split('=',1)
        if key.strip() in {'OPENAI_API_KEY','OPENAI_BASE_URL'}:os.environ[key.strip()]=value.strip().strip('"').strip("'")
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.types import RobotProfile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.agent import BoundedAgent,NavigationTools
from mesh_semantic_nav.language import GPTClient,BudgetLedger
bundle=MapBundle.load(R/'artifacts/scene1-map');profile=RobotProfile(**json.loads(Path(a.profile).read_text()))
grid=build_grid(bundle,'0',profile,.05)
config=json.loads((Path(os.environ.get('MESHNAV_SOURCE_ROOT',R/'source'))/'configs/gpt.json').read_text());config['https_proxy']='http://127.0.0.1:18796'
ledger=BudgetLedger(R/'api/budget.sqlite',5.)
client=GPTClient(R/'api/cache',ledger,config)
tools=NavigationTools(bundle,grid,RegionCompiler(bundle,profile,True),RegionPlanner(),grid.cell((-1.65,-1.55)))
started=time.perf_counter(); result=BoundedAgent(client).run('去茶桌附近',tools,{'kind':'world','yaw':0.})
result.update(wall_s=time.perf_counter()-started,map_hash=bundle.fingerprint,robot_profile=asdict(profile),
    validation_kind='real_API_grounding_and_planning_not_physical_execution',ledger=ledger.summary())
output=Path(a.output)
if output.exists():raise FileExistsError(output)
output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:result.get(k) for k in ['status','rounds','calls','wall_s']},ensure_ascii=False))
print(json.dumps({'committed_usd':ledger.summary()['committed_usd']}))
