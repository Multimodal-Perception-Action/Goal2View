"""Real-map query/index/compression acceptance; no physical or semantic SR claim."""
import argparse, json, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.types import RobotProfile
from mesh_semantic_nav.geometry import build_grid,GeometryStore
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.language import intent_from_record,RuleParser
from mesh_semantic_nav.compression import compress,load_policy,static_route_priorities

p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--profile',required=True)
p.add_argument('--tasks',required=True);p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
bundle=MapBundle.load(a.bundle);robot=RobotProfile(**json.loads(Path(a.profile).read_text()))
tasks=json.loads(Path(a.tasks).read_text())['tasks'];t=time.perf_counter()
grid=build_grid(bundle,'0',robot,.05);build_s=time.perf_counter()-t
full=RegionCompiler(bundle,robot,False);index=RegionCompiler(bundle,robot,True);bbox=RegionCompiler(bundle,robot,False,'bbox')
rows=[]
for case in tasks:
    if 'gold_intent' not in case:continue
    intent=intent_from_record(case['gold_intent'],bundle);start=grid.cell(case['start'])
    t=time.perf_counter();baseline=full.compile(intent,grid,start);cold_full=(time.perf_counter()-t)*1000
    t=time.perf_counter();cached=index.compile(intent,grid,start);cold_index=(time.perf_counter()-t)*1000
    assert all(np.array_equal(getattr(baseline,k),getattr(cached,k)) for k in ['semantic','standable','reachable'])
    t=time.perf_counter();index.compile(intent,grid,start);hot=(time.perf_counter()-t)*1000
    box_region=bbox.compile(intent,grid,start)
    union=np.count_nonzero(box_region.semantic|baseline.semantic)
    rows.append({'id':case['id'],'equivalent':True,'region_status':cached.status,'full_ms':cold_full,'index_ms':cold_index,'hot_ms':hot,
        'bbox_vs_exact_mask_iou':float(np.count_nonzero(box_region.semantic&baseline.semantic)/union) if union else 1.,
        'iou_scope':'representation_agreement_not_independent_semantic_accuracy'})
index_bytes=index.save_index(out/'index');reloaded=RegionCompiler(bundle,robot,True);reloaded.load_index(out/'index')
t=time.perf_counter()
geometry=GeometryStore(bundle)
metadata={'catalog':bundle.catalog,'profile':asdict(robot),'geometry':{e.id:geometry.footprint(e.id).wkb_hex for e in bundle.entities},'connections':[asdict(c) for c in bundle.connections]}
metadata_s=time.perf_counter()-t;t=time.perf_counter()
priors=static_route_priorities(grid,[(grid.cell(c['start']),grid.cell(c['goal'])) for c in tasks if 'goal' in c])
prior_s=time.perf_counter()-t
compressed=[]
for ratio in [1.,.5,.25,.125]:
    for strategy in ['geometry','route','route_detour']:
        t=time.perf_counter();data,stats=compress(grid,metadata,ratio,strategy,priors['route'],priors['detour']);stats['wall_s']=time.perf_counter()-t
        stats.update(ratio=ratio,strategy=strategy)
        if data:
            path=out/f'policy-{strategy}-{ratio}.msn';path.write_bytes(data)
            pb,g,_,pc=load_policy(path,True);assert not np.any(g.free & ~grid.free)
            stats['actual_file_bytes']=path.stat().st_size;assert stats['actual_file_bytes']<=stats['budget']
            agreements=[]
            for case in tasks:
                if 'gold_intent' not in case:continue
                intent=intent_from_record(case['gold_intent'],pb);start=g.cell(case['start'])
                exact=index.compile(intent,grid,start);approx=pc.compile(intent,g,start)
                union=np.count_nonzero(exact.semantic|approx.semantic)
                agreements.append(float(np.count_nonzero(exact.semantic&approx.semantic)/union) if union else 1.)
            stats['mean_semantic_mask_agreement_with_full']=float(np.mean(agreements))
            stats['occupancy_exact']=bool(np.array_equal(g.free,grid.free))
            stats['cost_including_metadata_and_applicable_prior_s']=stats['wall_s']+metadata_s+(prior_s if strategy!='geometry' else 0.)
        compressed.append(stats)
negatives=[{'id':c['id'],'actual':RuleParser().parse(c['instruction'],bundle,None).status,'expected':c['expected']} for c in tasks if c['class']=='negative_language']
result={'kind':'real_mesh_query_acceptance_not_navigation_SR','map_hash':bundle.fingerprint,'profile_hash':robot.fingerprint,'grid_build_s':build_s,'grid_shape':grid.free.shape,'free_cells':int(grid.free.sum()),'queries':rows,'negative_parser':negatives,'compression':compressed,
    'metadata_build_s':metadata_s,'static_prior_build_s':prior_s,'index_serialized_bytes':index_bytes,'index_logical_mask_bytes':index.cache_bytes,
    'ordinary_geometry_cache_bytes':sum(len(x.wkb) for x in full.geometry.footprints.values())}
(out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'queries':len(rows),'equivalent':all(r['equivalent'] for r in rows),'compression':compressed}),flush=True)
