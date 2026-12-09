"""Uniform scorer-only re-evaluation; never rewrites trajectories or v2 results."""
from pathlib import Path
from collections import Counter
import argparse,json,hashlib
from mesh_semantic_nav.bundle import MapBundle,file_hash
from mesh_semantic_nav.scoring_geometry import AnalyticAnnotationScorer,SCORING_GEOMETRY_PROTOCOL

p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
r=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
b=MapBundle.load(r/'artifacts/scene1-map');scorer=AnalyticAnnotationScorer(b)
(out/'protocol.json').write_text(json.dumps(dict(SCORING_GEOMETRY_PROTOCOL,map_hash=b.fingerprint,
    scorer_sha256=file_hash(Path(__file__).parents[1]/'src/mesh_semantic_nav/scoring_geometry.py')),indent=2))
methods={};summary={}
for name in ['region-cache','index']:
    run=r/f'artifacts/cache-56-{name}-v1';old=json.loads((run/'results.json').read_text());rows=[]
    for record in old:
        directory=run/record['task_id'];case=json.loads((directory/'config.json').read_text())
        trajectory=json.loads((directory/'physical_trajectory.json').read_text())
        score=scorer.score(record,trajectory,case['gold_intent']['expression'],case['scoring_annotation'])
        rows.append({'id':record['task_id'],'condition':record['condition'],'old_score':record['endpoint_score'],
            'new_score':score,'trajectory_sha256':file_hash(directory/'physical_trajectory.json'),
            'config_sha256':file_hash(directory/'config.json')})
    methods[name]=rows
    summary[name]={group:{'tasks':sum(x['condition']==group for x in rows),
        'v2_success':sum(x['old_score']['physical_success'] is True for x in rows if x['condition']==group),
        'v3_success':sum(x['new_score']['physical_success'] is True for x in rows if x['condition']==group)} for group in sorted({x['condition'] for x in rows})}
    (out/f'{name}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
(out/'summary.json').write_text(json.dumps({'protocol_version':3,'summary':summary,'scope':'scoring correction, not new navigation performance','api_calls':0},indent=2))
print(json.dumps(summary),flush=True)
