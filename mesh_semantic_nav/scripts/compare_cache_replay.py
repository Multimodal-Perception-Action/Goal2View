"""Paired REGION-COMPUTATION benchmark on the same real observations.

Reconstructs every actual compile trigger outside the timer. Geometry, mask
computation and connectivity are timed; sensor replay and planning are NOT.
Alternates method order, resets both caches per episode, preserves exact masks.
"""
from pathlib import Path
import argparse,json,time,copy,hashlib,os
import numpy as np
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.types import RobotProfile,Observation
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.dynamics import EvidenceMap
from mesh_semantic_nav.language import intent_from_record

p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--run',required=True)
p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=3);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False);run=Path(a.run)
b=MapBundle.load(a.bundle);robot=RobotProfile(**json.loads((run/'robot_profile.json').read_text()));grid=build_grid(b,'0',robot,.05)
results=json.loads((run/'results.json').read_text());rows=[];preparation=[]
def mask_hash(region):
    h=hashlib.sha256()
    for name in ['semantic','standable','reachable']:h.update(getattr(region,name).tobytes())
    return h.hexdigest()
for i,row in enumerate(results):
    directory=run/row['task_id'];case=json.loads((directory/'config.json').read_text());intent=intent_from_record(case['gold_intent'],b)
    observations=[json.loads(s) for s in (directory/'trajectory.jsonl').read_text().splitlines()]
    g=copy.deepcopy(grid);evidence=EvidenceMap(g,robot);snapshots=[];began=time.perf_counter()
    effective_changes=redundant_overlay_changes=entity_changes=0
    for record in observations:
        data=record['observation'].copy()
        for name in ['scan_angles','scan_ranges']:data[name]=np.asarray(data[name])
        free_before=g.free.copy()
        delta=evidence.observe(Observation(**data),np.asarray(record['pose_estimate']))
        if delta.cells:
            if np.array_equal(free_before,g.free):redundant_overlay_changes+=1
            else:effective_changes+=1
        entity_changes+=bool(delta.entity_ids)
        if not snapshots or delta.cells:
            snapshots.append((g.dynamic_blocked.copy(),g.version,g.cell(record['pose_estimate'])))
    expected=row.get('compiler_statistics',{}).get('compile_calls')
    if len(snapshots)!=expected:raise AssertionError(f'Compile trigger mismatch {row["task_id"]}: {len(snapshots)} != {expected}')
    preparation.append({'id':row['task_id'],'observations':len(observations),'compile_triggers':len(snapshots),
        'effective_free_changes':effective_changes,'overlay_changes_without_free_change':redundant_overlay_changes,
        'entity_change_observations':entity_changes,'preparation_s':time.perf_counter()-began})
    for repetition in range(a.repeats):
        pair={};hashes={}
        order=['region','primitive'] if (i+repetition)%2==0 else ['primitive','region']
        for method in order:
            began=time.perf_counter();compiler=RegionCompiler(b,robot,cache_policy=method)
            init_ms=(time.perf_counter()-began)*1000;elapsed=[];hashes[method]=[]
            replay_grid=copy.deepcopy(grid)
            for dynamic,version,start in snapshots:
                replay_grid.dynamic_blocked=dynamic.copy();replay_grid.version=version
                began=time.perf_counter();region=compiler.compile(intent,replay_grid,start);elapsed.append((time.perf_counter()-began)*1000)
                hashes[method].append(mask_hash(region))
            pair[method]={'init_ms':init_ms,'cold_ms':elapsed[0],'warm_total_ms':sum(elapsed[1:]),'total_compile_ms':sum(elapsed),
                'warm_median_ms':float(np.median(elapsed[1:])) if len(elapsed)>1 else None,'statistics':compiler.statistics()}
        if hashes['region']!=hashes['primitive']:raise AssertionError('Ordinary cache and index masks differ: '+row['task_id'])
        rows.append({'id':row['task_id'],'annotation_id':case['annotation_id'],'condition':case['condition'],
            'repeat':repetition,'order':order,'equivalent':True,'methods':pair})
    if i%8==0:print(json.dumps({'completed_cases':i+1,'total':len(results)}),flush=True)
summary={method:{'total_compile_ms_by_repeat':[sum(x['methods'][method]['total_compile_ms'] for x in rows if x['repeat']==j) for j in range(a.repeats)],
    'warm_total_ms_by_repeat':[sum(x['methods'][method]['warm_total_ms'] for x in rows if x['repeat']==j) for j in range(a.repeats)]} for method in ['region','primitive']}
data={'scope':'region computation replay only; same real sensor inputs; no GPU or API calls',
    'cases':len(results),'repeats':a.repeats,'equivalent':True,'preparation':preparation,'summary':summary,'pairs':rows,
    'thread_environment':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},
    'source_run':str(run),'map_hash':b.fingerprint,'scoring_protocol':2,
    'replay_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(out/'result.json').write_text(json.dumps(data,indent=2));print(json.dumps(summary))
