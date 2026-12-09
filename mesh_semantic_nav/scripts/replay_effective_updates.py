"""Same-sensor A/B replay of shared update suppression for BOTH cache methods.

Computes identical region masks and full route results at recorded planning
points. No simulated physics or inferred closed-loop success claims.
"""
from pathlib import Path
import argparse,json,time,copy,hashlib,resource
import numpy as np
from mesh_semantic_nav.bundle import MapBundle,file_hash
from mesh_semantic_nav.types import RobotProfile,GoalIntent,Observation
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.dynamics import EvidenceMap
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.update_gate import EffectiveUpdateGate

p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--run',required=True);p.add_argument('--output',required=True);p.add_argument('--task');a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False);run=Path(a.run)
b=MapBundle.load(a.bundle);robot=RobotProfile(**json.loads((run/'robot_profile.json').read_text()));base=build_grid(b,'0',robot,.05)
source=json.loads((run/'results.json').read_text());rows=[];preparation=[]
if a.task:source=[r for r in source if r['task_id']==a.task]
def signature(region):
    h=hashlib.sha256()
    for key in ['semantic','standable','reachable']:h.update(getattr(region,key).tobytes())
    h.update(region.status.encode());return h.hexdigest()
try:
    for n,row in enumerate(source):
        directory=run/row['task_id'];case=json.loads((directory/'config.json').read_text());intent=GoalIntent('resolved',case['gold_intent']['expression'])
        observations=[json.loads(x) for x in (directory/'trajectory.jsonl').read_text().splitlines()]
        g=copy.deepcopy(base);evidence=EvidenceMap(g,robot);snapshots=[];prep_start=time.perf_counter();triggers=0
        for record in observations:
            data=record['observation'].copy()
            for name in ['scan_angles','scan_ranges']:data[name]=np.asarray(data[name])
            delta=evidence.observe(Observation(**data),np.asarray(record['pose_estimate']))
            compile_due=not snapshots or bool(delta.cells);triggers+=int(compile_due)
            snapshots.append({'blocked':g.dynamic_blocked.copy(),'version':g.version,'start':g.cell(record['pose_estimate']),
                'overlay':bool(delta.cells),'compile':compile_due,'plan':'selected_goal' in record,'recorded_goal':record.get('selected_goal')})
        assert triggers==row['compiler_statistics']['compile_calls']
        preparation.append({'task':row['task_id'],'observations':len(snapshots),'original_compiles':triggers,'wall_s':time.perf_counter()-prep_start})
        variants=[('region','overlay'),('region','effective'),('primitive','overlay'),('primitive','effective')]
        if n%2:variants.reverse()
        outputs={};checks={};debug={}
        for method,mode in variants:
            g=copy.deepcopy(base);compiler=RegionCompiler(b,robot,cache_policy=method);planner=RegionPlanner();gate=EffectiveUpdateGate()
            held=None;route=None;compile_ms=gate_ms=planner_ms=0.;calls=plans=0;hashes=[];paths=[];geometry_reference_mismatches=0;details=[]
            for step,snap in enumerate(snapshots):
                g.dynamic_blocked=snap['blocked'];g.version=snap['version'];start=snap['start']
                if mode=='effective':
                    t=time.perf_counter();decision=gate.decide(g,start,compiler.key(intent.expression,g),snap['overlay']);gate_ms+=(time.perf_counter()-t)*1000
                    refresh=held is None or decision['refresh_region']
                else:refresh=snap['compile'];decision={'replan':True}
                if refresh:
                    t=time.perf_counter();held=compiler.compile(intent,g,start);compile_ms+=(time.perf_counter()-t)*1000;calls+=1
                hashes.append(signature(held))
                details.append({'step':step,'start':start,'overlay':snap['overlay'],'refresh':refresh,'decision':decision,
                    'status':held.status,'counts':[int(getattr(held,k).sum()) for k in ['semantic','standable','reachable']],
                    'component':gate.component,'plan_due':snap['plan']})
                if snap['plan']:
                    if mode=='overlay' or decision['replan'] or not gate.can_reuse_plan(start) or route is None or not route.cells:
                        t=time.perf_counter();route=planner.plan(g,held,start);planner_ms+=(time.perf_counter()-t)*1000;plans+=1;gate.planned(start)
                    expected=tuple(snap['recorded_goal']) if snap['recorded_goal'] is not None else None
                    if route.goal!=expected:geometry_reference_mismatches+=1
                    paths.append((route.goal,tuple(route.cells)))
                    details[-1]['goal']=route.goal;details[-1]['path']=route.cells
            key=method+'_'+mode;checks[key]=(hashes,paths)
            debug[key]=details
            outputs[key]={'region_calls':calls,'plan_calls':plans,'region_ms':compile_ms,'gate_ms':gate_ms,'planner_ms':planner_ms,
                'total_measured_ms':compile_ms+gate_ms+planner_ms,'gate':gate.statistics(),
                'physical_record_goal_mismatches':geometry_reference_mismatches,'compiler':compiler.statistics()}
        reference=checks['region_overlay']
        for key,got in checks.items():
            if reference!=got:
                (out/'failure_detail.json').write_text(json.dumps({'task':row['task_id'],'failing':key,
                    'region_mismatch_steps':[i for i,(x,y) in enumerate(zip(reference[0],got[0])) if x!=y],
                    'path_mismatch_indices':[i for i,(x,y) in enumerate(zip(reference[1],got[1])) if x!=y],
                    'details':debug},indent=2))
                raise AssertionError(f'Region/route mismatch: {row["task_id"]} {key}')
            if outputs[key]['physical_record_goal_mismatches']:raise AssertionError(f'Recorded goal mismatch: {row["task_id"]} {key}')
        rows.append({'task':row['task_id'],'exact_equal':True,'variants':outputs,'observation_sha256':file_hash(directory/'trajectory.jsonl')})
        (out/'partial_results.json').write_text(json.dumps({'rows':rows,'preparation':preparation},indent=2))
        (out/'progress.json').write_text(json.dumps({'completed':len(rows),'total':len(source),'latest':row['task_id']}))
        if n%8==0:print(json.dumps({'completed':len(rows),'total':len(source)}),flush=True)
    keys=list(rows[0]['variants']);summary={}
    for key in keys:
        summary[key]={field:sum(row['variants'][key][field] for row in rows) for field in ['region_calls','plan_calls','region_ms','gate_ms','planner_ms','total_measured_ms']}
    (out/'result.json').write_text(json.dumps({'scope':'one paired computational replay, not new physical navigation or a latency significance test',
        'exact_equal':True,'tasks':len(rows),'summary':summary,'rows':rows,'preparation':preparation,
        'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'api_calls':0},indent=2))
    (out/'status.json').write_text(json.dumps({'state':'finished','failure':None}));print(json.dumps(summary),flush=True)
except BaseException as exc:
    (out/'status.json').write_text(json.dumps({'state':'finished','failure':repr(exc)}));raise
