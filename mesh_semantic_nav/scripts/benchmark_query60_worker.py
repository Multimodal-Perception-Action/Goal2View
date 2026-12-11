"""One fresh CPU process, one cache method/budget/repetition; no APIs or Isaac."""
from pathlib import Path
import argparse,json,time,resource,os
import numpy as np
import psutil
from mesh_semantic_nav.bundle import MapBundle,file_hash
from mesh_semantic_nav.types import RobotProfile,GoalIntent,Grid
from mesh_semantic_nav.query_cache import ComparisonCompiler

p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--inputs',required=True)
p.add_argument('--method',choices=['whole','memo','dependency'],required=True);p.add_argument('--budget',type=int,required=True)
p.add_argument('--repeat',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output)
if out.exists():raise FileExistsError(out)
inputs=Path(a.inputs);manifest=json.loads((inputs/'queries.json').read_text())
assert file_hash(inputs/'queries.json')==(inputs/'queries.sha256').read_text().strip()
prep=json.loads((inputs/'preparation.json').read_text())
assert all(file_hash(inputs/name)==h for name,h in prep['grid_hashes'].items())
assert file_hash(inputs/'reference.npz')==prep['reference_sha256']
b=MapBundle.load(a.bundle);assert b.fingerprint==manifest['map_hash']
robot=RobotProfile(**manifest['robot']);began=time.perf_counter();compiler=ComparisonCompiler(b,robot,a.method,a.budget)
init_ms=(time.perf_counter()-began)*1000;reference=np.load(inputs/'reference.npz')['masks'];rows=[]
process=psutil.Process();base_rss=process.memory_info().rss;start_wall=time.perf_counter();state=-1;load_start=os.getloadavg()
for i,q in enumerate(manifest['queries']):
    update_ms=0.;external_revision_ms=0.
    if str(i) in manifest['events']:
        event=manifest['events'][str(i)];transform=np.eye(4);transform[:3,3]=event['translation']
        began=time.perf_counter();b.revise_entity(event['entity'],transform=transform);external_revision_ms=(time.perf_counter()-began)*1000
        began=time.perf_counter();compiler.invalidate([event['entity']]);update_ms=(time.perf_counter()-began)*1000
    if state!=q['grid_state']:
        state=q['grid_state']
        with np.load(inputs/f'grid-{state}.npz') as g: grid=Grid(tuple(g['origin']),float(g['resolution']),g['supported'],g['static_blocked'],'0',float(g['z']),g['dynamic_blocked'],state)
    previous=compiler.statistics();began=time.perf_counter()
    region=compiler.compile(GoalIntent('resolved',q['expression']),grid,grid.cell(q['start_xy']))
    query_ms=(time.perf_counter()-began)*1000
    actual=np.stack([region.semantic,region.standable,region.reachable])
    if not np.array_equal(actual,reference[i]):raise AssertionError(f'Mask mismatch {a.method} {q["id"]}')
    stats=compiler.statistics();assert stats['serialized_bytes']<=a.budget
    rows.append({'id':q['id'],'group':q['group'],'update_relation':q.get('update_relation'),'query_ms':query_ms,'update_ms':update_ms,
        'external_map_revision_ms':external_revision_ms,'exact_equal':True,'semantic_cells':int(region.semantic.sum()),'reachable_cells':int(region.reachable.sum()),
        'geometry_evaluations_delta':stats['geometry_evaluations']-previous['geometry_evaluations'],
        'expression_evaluations_delta':stats['expression_evaluations']-previous['expression_evaluations'],
        'semantic_hits_delta':stats['semantic_cache_hits']-previous['semantic_cache_hits'],
        'cache':stats,'rss_bytes':process.memory_info().rss})
data={'method':a.method,'budget':a.budget,'repeat':a.repeat,'rows':rows,'all_equal':True,'init_ms':init_ms,
    'query_total_ms':sum(x['query_ms'] for x in rows),'update_total_ms':sum(x['update_ms'] for x in rows),
    'external_map_revision_total_ms':sum(x['external_map_revision_ms'] for x in rows),'validation_inclusive_wall_s':time.perf_counter()-start_wall,
    'rss_baseline_bytes':base_rss,'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
    'process_memory_scope':'Linux process RSS includes input Mesh, validation arrays and GEOS; not cache-only memory',
    'cache_memory_scope':'actual uncompressed pickle bytes of geometry, masks, keys, dependencies, reverse index and LRU order',
    'inputs_sha256':file_hash(inputs/'queries.json'),'host_load_start':load_start,'host_load_end':os.getloadavg(),
    'thread_environment':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},'api_calls':0}
out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(data,indent=2));print(json.dumps({k:data[k] for k in ['method','budget','repeat','query_total_ms','update_total_ms','all_equal']}),flush=True)
