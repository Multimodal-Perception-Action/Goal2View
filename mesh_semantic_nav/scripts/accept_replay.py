"""Compare full-region and indexed updates on one measured sensor trajectory."""
import argparse,json,time
from pathlib import Path
import numpy as np
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.types import RobotProfile
from mesh_semantic_nav.language import intent_from_record
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.evaluation import replay
p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--profile',required=True)
p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False);run=Path(a.run)
bundle=MapBundle.load(a.bundle);profile=RobotProfile(**json.loads(Path(a.profile).read_text()))
case=json.loads((run/'config.json').read_text());intent=intent_from_record(case['gold_intent'],bundle)
observations=[json.loads(line) for line in (run/'trajectory.jsonl').read_text().splitlines()]
if not observations:raise ValueError('Empty physical observation replay is not acceptance')
t=time.perf_counter();result=replay(bundle,lambda:build_grid(bundle,case.get('floor','0'),profile,.05),profile,intent,case['start'],observations)
result['observation_count']=len(observations);result['wall_s']=time.perf_counter()-t
result['summary']={key:{'total_ms':sum(x['elapsed_ms'] for x in value['records']),
    'median_ms':float(np.median([x['elapsed_ms'] for x in value['records']])),
    'hits':value['hits'],'misses':value['misses'],'cache_bytes':value['cache_bytes']} for key,value in result['methods'].items()}
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['summary']))
