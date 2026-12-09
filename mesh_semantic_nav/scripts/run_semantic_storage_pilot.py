"""CPU-only, fixed-intent semantic-map storage pilot with isolated policy workers.

Queries use canonical structured intents to isolate map loss from language
errors. Reference masks mean full-map fidelity, NOT independent human semantics.
Observed obstacle masks are revealed equally to workers after compression.
No API, physical simulation, or full-Mesh fallback exists in a policy worker.
"""
from pathlib import Path
from dataclasses import asdict
import argparse, copy, json, os, subprocess, sys, time, traceback
import numpy as np
import psutil
from scipy.ndimage import label
from mesh_semantic_nav.bundle import MapBundle, file_hash
from mesh_semantic_nav.types import RobotProfile, GoalIntent, Grid
from mesh_semantic_nav.geometry import build_grid, GeometryStore
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.compression import compress, load_policy
from mesh_semantic_nav.storage_baselines import connectivity_priorities, compress_connectivity, mask_overlap, freeze_obstacle_events, route_priorities_from_paths, navigation_metadata


def write_json(path, data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def grid_copy(grid):
    return Grid(grid.origin,grid.resolution,grid.supported.copy(),grid.static_blocked.copy(),
                grid.floor,grid.z,grid.dynamic_blocked.copy(),grid.version)


def apply_event(grid,event):
    if event.get('status')!='frozen':return
    cells=np.asarray(event['cells'],int)
    if len(cells):grid.dynamic_blocked[cells[:,0],cells[:,1]]=True
    grid.version+=1


def path_length(path,resolution):
    return float(sum(np.linalg.norm(np.subtract(a,b)) for a,b in zip(path,path[1:]))*resolution)


def load_protocol_oracles(tasks, task_path, grid, oracle_root=None):
    """Parent/scorer only. These are frozen protocol silver labels, not humans."""
    result={}; provenance={}
    roots=[Path(oracle_root)] if oracle_root else [Path(task_path).parent,Path(task_path).parent.parent]
    for task in tasks:
        if not task.get('oracle_npz'):continue
        candidates=[(root/str(task['oracle_npz'])).resolve() for root in roots]
        selected=next((p for root,p in zip(roots,candidates)
                       if p.is_relative_to(root.resolve()) and p.is_file()),None)
        if selected is None:raise FileNotFoundError('Declared protocol oracle missing: '+task['oracle_npz'])
        source_grid=selected.parent/'grid.npz'
        with np.load(source_grid) as source:
            assert tuple(source['supported'].shape)==grid.supported.shape
            assert np.array_equal(source['origin'],grid.origin)
            assert float(source['resolution'])==grid.resolution
            assert np.array_equal(source['supported'],grid.supported)
            assert np.array_equal(source['static_blocked'],grid.static_blocked)
            assert np.array_equal(source['dynamic_blocked'],grid.dynamic_blocked)
        with np.load(selected) as source:
            result[task['id']]=np.stack([source[task['oracle_key']+'__'+layer]
                                       for layer in ['semantic','standable','reachable']]).astype(bool)
        provenance[str(selected)]={'sha256':file_hash(selected),'grid_sha256':file_hash(source_grid),
                                   'label_kind':'protocol_silver_human_review_pending'}
    return result,provenance


def oracle_after_event(masks,grid,start,event):
    if event.get('status')!='frozen':return masks.copy()
    changed=grid_copy(grid);apply_event(changed,event)
    standable=masks[0] & changed.free
    labels,_=label(changed.free);reachable=np.zeros_like(standable)
    r,c=start
    if 0<=r<labels.shape[0] and 0<=c<labels.shape[1] and labels[r,c]:
        reachable=standable & (labels==labels[r,c])
    return np.stack([masks[0],standable,reachable])


def evaluate(compiler,grid,query,event):
    start=tuple(query['start_cell']); intent=GoalIntent('resolved',query['expression'])
    stages={}; masks={}
    for condition in ['static','obstacle']:
        if condition=='obstacle' and event.get('status')!='frozen':
            stages[condition]={'status':'not_evaluated','reason':event['status']};continue
        current=grid_copy(grid)
        if condition=='obstacle':apply_event(current,event)
        began=time.perf_counter();region=compiler.compile(intent,current,start)
        query_ms=(time.perf_counter()-began)*1000
        began=time.perf_counter();plan=RegionPlanner().plan(current,region,start)
        planning_ms=(time.perf_counter()-began)*1000
        masks[condition]=np.stack([region.semantic,region.standable,region.reachable])
        stages[condition]={'status':region.status,'plan_found':bool(plan.cells),
            'goal':list(plan.goal) if plan.goal is not None else None,
            'path':[[int(r),int(c)] for r,c in plan.cells],
            'path_length_m':path_length(plan.cells,current.resolution),
            'query_ms':query_ms,'planning_ms':planning_ms}
    return stages,masks


def worker(args):
    out=Path(args.worker_output);out.mkdir(parents=True,exist_ok=False)
    # The only map constructor called by this branch reads the budgeted policy.
    # No full-Mesh path, full reference mask, or reference route is in its inputs.
    began=time.perf_counter();bundle,grid,profile,compiler=load_policy(args.worker_policy,indexed=False)
    load_ms=(time.perf_counter()-began)*1000
    queries=json.loads(Path(args.worker_queries).read_text(encoding='utf-8'))['queries']
    events=json.loads(Path(args.worker_events).read_text(encoding='utf-8'))['events']
    assert bundle.vertices.size==bundle.triangles.size==0
    rows=[];arrays={};process=psutil.Process();rss_samples=[process.memory_info().rss]
    for i,query in enumerate(queries):
        try:
            stages,masks=evaluate(compiler,grid,query,events[query['id']])
            rows.append({'id':query['id'],'index':i,'stages':stages})
            for condition,value in masks.items():arrays[f'{i}_{condition}']=value
        except Exception as exc:
            # A lost/approximated semantic geometry is a method failure, never
            # repaired by consulting the original map or dropping this task.
            rows.append({'id':query['id'],'index':i,'failure':type(exc).__name__,'detail':str(exc)})
        rss_samples.append(process.memory_info().rss)
    np.savez_compressed(out/'masks.npz',**arrays)
    write_json(out/'results.json',{'rows':rows,'load_ms':load_ms,
        'policy_sha256':file_hash(args.worker_policy),'policy_bytes':Path(args.worker_policy).stat().st_size,
        'sampled_peak_process_rss_bytes':max(rss_samples),
        'rss_scope':'policy process including interpreter decoded map temporary arrays and validation output',
        'full_mesh_available_to_policy':False,'api_calls':0,'physics_tasks':0})


def select_tasks(payload,smoke=False,limit=None):
    raw=payload.get('intents') or payload['tasks']
    by_id={}
    for task in raw:
        if task.get('variant',0)!=0:continue
        ident=task.get('intent_id',task['id'])
        if ident not in by_id:by_id[ident]=dict(task,id=ident)
    tasks=list(by_id.values())
    if smoke:
        groups={}
        for task in tasks:groups.setdefault(task.get('group','unspecified'),[]).append(task)
        # Frozen manifest order, up to three intents in every stratum.
        tasks=[task for group in groups.values() for task in group[:3]]
    if limit is not None:tasks=tasks[:limit]
    return tasks


def main(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    status=out/'status.json';started=time.perf_counter()
    try:
        write_json(status,{'state':'preparing','api_calls':0,'physics_tasks':0})
        bundle=MapBundle.load(args.bundle)
        profile=RobotProfile(**json.loads(Path(args.profile).read_text(encoding='utf-8')))
        payload=json.loads(Path(args.tasks).read_text(encoding='utf-8'))
        if payload.get('map_hash'):assert payload['map_hash']==bundle.fingerprint
        tasks=select_tasks(payload,args.smoke,args.limit_intents)
        if args.scene_id:tasks=[t for t in tasks if t.get('scene_id')==args.scene_id]
        scene_ids={t['scene_id'] for t in tasks if t.get('scene_id')}
        if len(scene_ids)>1:raise ValueError('Use per-scene tasks.json or explicit --scene-id; cannot mix scenes')
        adjacent_manifest=Path(args.tasks).parent/'manifest.json'
        if adjacent_manifest.is_file():
            scene_manifest=json.loads(adjacent_manifest.read_text(encoding='utf-8'))
            if scene_manifest.get('map_hash'):assert scene_manifest['map_hash']==bundle.fingerprint
            if scene_manifest.get('robot'):assert RobotProfile(**scene_manifest['robot']).fingerprint==profile.fingerprint
            if args.grid and 'grid.npz' in scene_manifest.get('files',{}):
                assert file_hash(args.grid)==scene_manifest['files']['grid.npz']
        for scene_manifest in payload.get('scenes',[]):
            if scene_manifest.get('scene_id') in scene_ids:
                assert scene_manifest['map_hash']==bundle.fingerprint
                assert RobotProfile(**scene_manifest['robot']).fingerprint==profile.fingerprint
        floor=args.floor or (tasks[0].get('floor','0') if tasks else '0')
        if args.grid:
            with np.load(args.grid) as a:
                grid=Grid(tuple(a['origin']),float(a['resolution']),a['supported'],a['static_blocked'],
                          floor,float(a['z']) if 'z' in a else 0.,a['dynamic_blocked'] if 'dynamic_blocked' in a else None)
        else:grid=build_grid(bundle,floor,profile,args.resolution)
        silver,silver_provenance=load_protocol_oracles(tasks,args.tasks,grid,args.oracle_root)
        write_json(out/'protocol-oracle-provenance.json',silver_provenance)
        queries=[];excluded=[]
        for task in tasks:
            if task.get('expected_status')!='resolved':
                excluded.append({'id':task['id'],'reason':'negative_or_ambiguous_not_a_navigation_goal',
                                 'expected_status':task.get('expected_status')});continue
            expression=task.get('canonical_expression')
            if expression is None:raise ValueError('Resolved task lacks frozen canonical_expression: '+task['id'])
            if task.get('floor',floor)!=floor:raise ValueError('This pilot requires one explicit floor per invocation')
            start=task.get('start_xyyaw',task.get('start_xy',task.get('start')))
            if start is None:raise ValueError('Task lacks frozen start: '+task['id'])
            queries.append({'id':task['id'],'expression':expression,'start_cell':list(grid.cell(start[:2])),
                            'floor':floor,'group':task.get('group')})
        if not queries:raise ValueError('No resolved fixed intents')
        write_json(out/'policy-queries.json',{'queries':queries,'input_kind':'frozen_correct_structured_intents',
                                             'full_mesh_or_reference_masks_included':False})
        write_json(out/'excluded-intents.json',excluded)
        geometry=GeometryStore(bundle)
        build_start=time.perf_counter()
        metadata={'source_map_hash':bundle.fingerprint,'catalog':bundle.catalog,'profile':asdict(profile),
            'geometry':{e.id:geometry.footprint(e.id).wkb_hex for e in bundle.entities},
            'connections':[asdict(c) for c in bundle.connections]}
        if args.metadata_mode=='navigation':metadata=navigation_metadata(metadata)
        metadata_ms=(time.perf_counter()-build_start)*1000
        exact=RegionCompiler(bundle,profile,cache_policy='none');exact.geometry=geometry
        paths=[];terminal_pairs=[];reference={};ref_masks={};terminal_grounding_ms=0.
        # First evaluate the full static map. This is a representation-fidelity
        # reference and determines all static task priors before events exist.
        for i,query in enumerate(queries):
            stages,masks=evaluate(exact,grid,query,{'status':'not_frozen_yet'})
            reference[query['id']]={'index':i,'stages':stages}
            ref_masks[f'{i}_static']=masks['static']
            path=stages['static']['path'];paths.append((query['id'],path))
            terminal_grounding_ms+=stages['static']['query_ms']+stages['static']['planning_ms']
            if path:terminal_pairs.append((tuple(query['start_cell']),tuple(path[-1])))
        route_priors=route_priorities_from_paths(grid,[path for _,path in paths])
        route_prior_ms=route_priors['route_build_ms']
        connect_priors=connectivity_priorities(grid,terminal_pairs,args.tile)
        write_json(out/'static-priorities.json',{'route':route_priors,'connectivity':connect_priors,
            'task_conditioned_build_cost_ms':{'terminal_grounding':terminal_grounding_ms,
                'route':route_prior_ms,'detour':route_priors['detour_build_ms'],'connectivity':connect_priors['build_ms']}})
        # Frozen random seed + static reference route; not selected for which
        # method succeeds or whether a bypass happens to exist.
        events=freeze_obstacle_events(grid,paths,args.event_seed,args.obstacle_radius)
        write_json(out/'observed-events.json',events)
        for i,query in enumerate(queries):
            event=events['events'][query['id']]
            if event['status']=='frozen':
                stages,masks=evaluate(exact,grid,query,event)
                reference[query['id']]['stages']['obstacle']=stages['obstacle']
                ref_masks[f'{i}_obstacle']=masks['obstacle']
        silver_masks={}
        for i,query in enumerate(queries):
            if query['id'] not in silver:continue
            silver_masks[f'{i}_static']=silver[query['id']]
            event=events['events'][query['id']]
            if event['status']=='frozen':
                silver_masks[f'{i}_obstacle']=oracle_after_event(silver[query['id']],grid,query['start_cell'],event)
        write_json(out/'reference.json',reference)
        np.savez_compressed(out/'reference-masks.npz',**ref_masks)
        write_json(out/'inputs.json',{'bundle_hash':bundle.fingerprint,'tasks_sha256':file_hash(args.tasks),
            'profile_sha256':file_hash(args.profile),'floor':floor,'resolution':grid.resolution,
            'semantic_ground_truth':'full_map_fidelity_only_not_human_language_annotation',
            'metadata_build_ms':metadata_ms,'independent_intents_selected':len(tasks),
            'resolved_intents':len(queries),'negative_or_ambiguous':len(excluded),
            'smoke':args.smoke,'metadata_mode':args.metadata_mode,
            'event_sha256':file_hash(out/'observed-events.json')})
        all_rows=[];compressions=[];maps=out/'policies';maps.mkdir()
        for ratio in args.ratios:
            for strategy in ['geometry','route','connectivity','route_detour']:
                name=f'{strategy}-{ratio:g}'
                write_json(status,{'state':'running','stage':name,'completed_policies':len(compressions)})
                began=time.perf_counter()
                if strategy=='connectivity':data,stats=compress_connectivity(grid,metadata,ratio,connect_priors,args.tile)
                else:data,stats=compress(grid,metadata,ratio,strategy,route_priors['route'],route_priors['detour'],args.tile)
                prior_ms=0.
                if strategy=='route':prior_ms=terminal_grounding_ms+route_prior_ms
                elif strategy=='route_detour':prior_ms=terminal_grounding_ms+route_prior_ms+route_priors['detour_build_ms']
                elif strategy=='connectivity':prior_ms=terminal_grounding_ms+connect_priors['build_ms']
                stats=dict(stats,strategy=strategy,ratio=ratio,compression_ms=(time.perf_counter()-began)*1000,
                           common_geometry_build_ms=metadata_ms,task_conditioned_prior_ms=prior_ms)
                stats['total_map_build_ms']=metadata_ms+prior_ms+stats['compression_ms']
                if compressions:assert stats['full_bytes']==compressions[0]['full_bytes']
                compressions.append(stats)
                if data is None:
                    all_rows.extend({'id':q['id'],'strategy':strategy,'ratio':ratio,'status':'infeasible_metadata_budget'} for q in queries)
                    write_json(out/'partial.json',{'compressions':compressions,'rows':all_rows});continue
                policy=maps/(name+'.bin');policy.write_bytes(data)
                assert len(data)<=stats['budget']
                worker_out=out/'workers'/name
                worker_out.parent.mkdir(exist_ok=True)
                log=out/(name+'.log')
                with log.open('w',encoding='utf-8') as stream:
                    subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker-policy',str(policy),
                        '--worker-queries',str(out/'policy-queries.json'),'--worker-events',str(out/'observed-events.json'),
                        '--worker-output',str(worker_out)],stdout=stream,stderr=subprocess.STDOUT,
                        check=True,timeout=args.worker_timeout)
                result=json.loads((worker_out/'results.json').read_text(encoding='utf-8'))
                _,compressed_grid,_,_=load_policy(policy,indexed=False)
                false_free=int((compressed_grid.free & ~grid.free).sum())
                assert false_free==0,'Compression created false-free cells'
                stats['false_free_cells']=false_free;stats['policy_load_ms']=result['load_ms']
                stats['sampled_peak_policy_rss_bytes']=result['sampled_peak_process_rss_bytes']
                with np.load(worker_out/'masks.npz') as predicted:
                    for item in result['rows']:
                        ident=item['id'];row={'id':ident,'strategy':strategy,'ratio':ratio,'false_free_cells':false_free}
                        if 'failure' in item:row.update(status='query_failure',failure=item['failure']);all_rows.append(row);continue
                        row['status']='evaluated';row['conditions']={}
                        i=item['index']
                        for condition in ['static','obstacle']:
                            key=f'{i}_{condition}'
                            if key not in predicted:
                                row['conditions'][condition]={'status':'not_evaluated'};continue
                            predicted_masks=predicted[key];expected_masks=ref_masks[key]
                            if ratio==1.:
                                assert np.array_equal(predicted_masks,expected_masks),'Full-budget policy changed exact region results'
                            stage=item['stages'][condition];ref_stage=reference[ident]['stages'][condition]
                            goal=tuple(stage['goal']) if stage['goal'] is not None else None
                            chosen_valid=bool(goal is not None and expected_masks[1][goal])
                            row['conditions'][condition]={
                                'region':{name:mask_overlap(predicted_masks[j],expected_masks[j]) for j,name in enumerate(['semantic','standable','reachable'])},
                                'full_map_route_exists':ref_stage['plan_found'],'policy_route_exists':stage['plan_found'],
                                'chosen_goal_valid_in_full_map':chosen_valid,
                                'valid_plan_retained':bool(stage['plan_found'] and chosen_valid),
                                'any_reference_goal_retained':bool((predicted_masks[2] & expected_masks[2]).any()),
                                'invalid_goal_selection':bool(stage['plan_found'] and not chosen_valid),
                                'path_length_m':stage['path_length_m'],'full_map_path_length_m':ref_stage['path_length_m'],
                                'query_ms':stage['query_ms'],'planning_ms':stage['planning_ms']}
                            if key in silver_masks:
                                oracle=silver_masks[key]
                                row['conditions'][condition]['protocol_silver_region']={
                                    name:mask_overlap(predicted_masks[j],oracle[j]) for j,name in enumerate(['semantic','standable','reachable'])}
                                row['conditions'][condition]['chosen_goal_in_protocol_silver']=bool(goal is not None and oracle[1][goal])
                        all_rows.append(row)
                write_json(out/'partial.json',{'compressions':compressions,'rows':all_rows})
        summary=[]
        for ratio in args.ratios:
            for strategy in ['geometry','route','connectivity','route_detour']:
                selected=[r for r in all_rows if r['ratio']==ratio and r['strategy']==strategy]
                stats=next(s for s in compressions if s['ratio']==ratio and s['strategy']==strategy)
                row={'ratio':ratio,'strategy':strategy,'status':stats['status'],'tasks':len(selected),
                    'bytes':stats.get('bytes'),'budget':stats['budget'],'full_bytes':stats['full_bytes'],
                    'infeasible_or_query_failures':sum(r['status']!='evaluated' for r in selected),
                    'compression_ms':stats['compression_ms'],'total_map_build_ms':stats['total_map_build_ms']}
                for condition in ['static','obstacle']:
                    conditions=[r.get('conditions',{}).get(condition,{}) for r in selected]
                    # Denominators come from the fixed full-map reference, not
                    # only successful policy evaluations. Infeasible budgets
                    # and query failures remain zero-retention observations.
                    eligible={ident for ident,v in reference.items() if v['stages'].get(condition,{}).get('plan_found')}
                    retained=sum(r['id'] in eligible and r.get('conditions',{}).get(condition,{}).get('valid_plan_retained',False) for r in selected)
                    unreachable=sum(v['stages'].get(condition,{}).get('plan_found') is False for v in reference.values())
                    row[condition]={'full_map_reachable_tasks':len(eligible),
                        'valid_plans_retained':retained,
                        'retention_rate':retained/len(eligible) if eligible else None,
                        'invalid_goal_selections':sum(c.get('invalid_goal_selection',False) for c in conditions),
                        'full_map_unreachable_tasks':unreachable}
                    silver_eligible={query['id'] for i,query in enumerate(queries)
                                     if f'{i}_{condition}' in silver_masks and silver_masks[f'{i}_{condition}'][2].any()}
                    if silver_masks:
                        correct=sum(r['id'] in silver_eligible and r.get('conditions',{}).get(condition,{}).get('policy_route_exists',False)
                                    and r.get('conditions',{}).get(condition,{}).get('chosen_goal_in_protocol_silver',False) for r in selected)
                        row[condition]['protocol_silver_reachable_tasks']=len(silver_eligible)
                        row[condition]['protocol_silver_valid_plans']=correct
                        row[condition]['protocol_silver_retention_rate']=correct/len(silver_eligible) if silver_eligible else None
                    for target,field in [('full_map','region'),('protocol_silver','protocol_silver_region')]:
                        scored=[c[field] for c in conditions if field in c]
                        if not scored:continue
                        row[condition][target+'_region_tasks_scored']=len(scored)
                        for layer in ['semantic','standable','reachable']:
                            for metric in ['precision','recall','iou']:
                                values=[m[layer][metric] for m in scored if m[layer][metric] is not None]
                                row[condition][target+'_'+layer+'_'+metric+'_mean']=float(np.mean(values)) if values else None
                summary.append(row)
        result={'summary':summary,'compressions':compressions,'rows':all_rows,
            'metadata_mode':args.metadata_mode,
            'metadata_build_ms':metadata_ms,'terminal_grounding_ms':terminal_grounding_ms,'route_prior_ms':route_prior_ms,
            'detour_prior_ms':route_priors['detour_build_ms'],'connectivity_prior_ms':connect_priors['build_ms'],
            'scope':'offline_compressed_map_fidelity_and_reachability_not_physical_navigation',
            'reference':'full_precision_policy_geometry_not_independent_human_semantic_ground_truth',
            'additional_oracle':'protocol_silver_human_review_pending' if silver_masks else None,
            'policy_worker_full_mesh_access':False,'api_calls':0,'physics_tasks':0}
        write_json(out/'results.json',result)
        write_json(status,{'state':'finished','failure':None,'wall_s':time.perf_counter()-started,
                           'policies':len(compressions),'evaluations':len(all_rows),'api_calls':0,'physics_tasks':0})
        print(json.dumps({'output':str(out),'policies':len(compressions),'evaluations':len(all_rows),'all_false_free_zero':True}),flush=True)
    except BaseException as exc:
        write_json(status,{'state':'finished','failure':repr(exc),'wall_s':time.perf_counter()-started})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ['bundle','profile','tasks','output','grid','floor','scene-id','oracle-root']:
        parser.add_argument('--'+key)
    parser.add_argument('--resolution',type=float,default=.05)
    parser.add_argument('--tile',type=int,default=4)
    parser.add_argument('--metadata-mode',choices=['full','navigation'],default='full',
                        help='Shared catalog representation; navigation omits unused source provenance fields')
    parser.add_argument('--ratios',type=float,nargs='+',default=[1.,.5,.25,.125])
    parser.add_argument('--event-seed',type=int,default=20261113)
    parser.add_argument('--obstacle-radius',type=float,default=.25,help='Already inflated configuration-space radius, metres')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--limit-intents',type=int)
    parser.add_argument('--worker-timeout',type=float,default=600.)
    for key in ['worker-policy','worker-queries','worker-events','worker-output']:
        parser.add_argument('--'+key)
    args=parser.parse_args()
    if args.worker_policy:worker(args)
    else:
        if not all([args.bundle,args.profile,args.tasks,args.output]):parser.error('--bundle, --profile, --tasks, --output are required')
        main(args)
