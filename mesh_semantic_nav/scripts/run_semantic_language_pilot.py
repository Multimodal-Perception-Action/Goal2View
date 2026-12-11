"""Fixed language pilot; real API, independent protocol masks, no physical claims."""
from pathlib import Path
from dataclasses import asdict
from collections import Counter
import argparse, json, time, hashlib
try:
    import resource
except ImportError:
    resource=None
import numpy as np
from mesh_semantic_nav.bundle import MapBundle, file_hash
from mesh_semantic_nav.types import RobotProfile, Grid, GoalIntent
from mesh_semantic_nav.language import RuleParser
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.query_cache_optimized import OptimizedComparisonCompiler
from mesh_semantic_nav.semantic_tools import SemanticNavigationTools
from mesh_semantic_nav.semantic_agent import BoundedSemanticAgent
from mesh_semantic_nav.semantic_experiment import (
    AuthorizedExperimentLedger,TrackedGPTClient,single_parse,normalized_expression,
    mask_metrics,compact_ledger,load_existing_api_environment)


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def score(task,intent,region,plan,oracle,grid):
    expected=task['expected_status'];resolved=intent.status=='resolved'
    canonical_ok=(normalized_expression(intent.expression,task['floor']) ==
                  normalized_expression(task['canonical_expression'],task['floor'])) if resolved and expected=='resolved' else None
    result={'expected_status':expected,'predicted_status':intent.status,
            'status_correct':intent.status==expected,'canonical_expression_correct':canonical_ok,
            'semantic_decision_correct':bool(intent.status==expected and (expected!='resolved' or canonical_ok)),
            'expected_region_status':task['expected_region_status'],
            'predicted_region_status':region.status if region is not None else None}
    if expected=='resolved':
        masks={name:oracle[task['oracle_key']+'__'+name] for name in ['semantic','standable','reachable']}
        result['regions']={name:mask_metrics(getattr(region,name) if region is not None else np.zeros_like(truth),truth)
                          for name,truth in masks.items()}
        goal=plan.goal if plan is not None and plan.cells else None
        valid=bool(goal is not None and masks['reachable'][goal])
        result.update(protocol_route_eligible=bool(masks['reachable'].any()),plan_found=goal is not None,
                      planned_goal_in_protocol_region=valid,
                      invalid_goal=bool(goal is not None and not masks['reachable'][goal]),
                      plan_goal=list(goal) if goal is not None else None,
                      planned_path_length_m=float(sum(np.linalg.norm(np.asarray(b)-a) for a,b in zip(plan.waypoints,plan.waypoints[1:]))) if goal is not None else None)
    else:
        result.update(protocol_route_eligible=False,plan_found=bool(plan is not None and plan.cells),
                      false_execution=bool(plan is not None and plan.cells))
    return result


def summarize(rows):
    output=[]
    for method in sorted({r['method'] for r in rows}):
        selected=[r for r in rows if r['method']==method];n=len(selected)
        positive=[r for r in selected if r['expected_status']=='resolved']
        negative=[r for r in selected if r['expected_status']!='resolved']
        eligible=[r for r in positive if r.get('protocol_route_eligible')]
        fresh=[r['elapsed_s'] for r in selected if r['api_events'] and all(e.get('status')=='ok' and not e.get('cached',False) for e in r['api_events'])]
        replay=[r['elapsed_s'] for r in selected if r['api_events'] and all(e.get('cached',False) for e in r['api_events'])]
        output.append({'method':method,'utterances':n,'semantic_decision_correct':sum(r['semantic_decision_correct'] for r in selected),
            'positive_canonical_correct':sum(bool(r['canonical_expression_correct']) for r in positive),'positive_count':len(positive),
            'unresolved_status_correct':sum(r['status_correct'] for r in negative),'unresolved_count':len(negative),
            'eligible_planned_goals_correct':sum(r.get('planned_goal_in_protocol_region',False) for r in eligible),'eligible_count':len(eligible),
            'invalid_planned_goals':sum(r.get('invalid_goal',False) for r in selected),
            'negative_wrong_plans':sum(r.get('false_execution',False) for r in selected),
            'runtime_status':dict(Counter(r['runtime_status'] for r in selected)),
            'request_count':sum(len(r['api_events']) for r in selected),
            'new_request_count':sum(not e.get('cached',False) for r in selected for e in r['api_events']),
            'incremental_estimated_cost_usd':sum(e.get('incremental_estimated_cost_usd',0) for r in selected for e in r['api_events']),
            'requests_with_unknown_usage':sum(e.get('status')=='error' for r in selected for e in r['api_events']),
            'cost_note':'Known usage only; errors are not free. Shared ledger retains unknown-cost reservations.',
            'median_total_s':float(np.median([r['elapsed_s'] for r in selected])),
            'fresh_only_median_s':float(np.median(fresh)) if fresh else None,'fresh_tasks':len(fresh),
            'replay_only_median_s':float(np.median(replay)) if replay else None,'replay_tasks':len(replay),
            'human_review_status':'pending','physical_success_rate':None})
    return output


def main(a):
    root=Path(a.dataset);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    dataset=json.loads((root/'tasks.json').read_text(encoding='utf-8'))
    provenance=json.loads((root/'dataset_manifest.json').read_text(encoding='utf-8'))
    if file_hash(root/'tasks.json')!=provenance['task_manifest_sha256'] or file_hash(root/'smoke.json')!=provenance['smoke_sha256']:
        raise ValueError('Dataset changed after freezing')
    selection=json.loads((root/'smoke.json').read_text(encoding='utf-8'))['tasks'] if a.smoke else dataset['tasks']
    if a.scene:selection=[t for t in selection if t['scene_id']==a.scene]
    if not 0<=a.shard_index<a.shard_count:raise ValueError('Invalid deterministic shard')
    selection=[t for index,t in enumerate(selection) if index%a.shard_count==a.shard_index]
    if not selection:raise ValueError('Empty predeclared task selection')
    configs=json.loads((root/'frozen_scene_roles.json').read_text(encoding='utf-8'))['scenes']
    config=json.loads(Path(a.api_config).read_text(encoding='utf-8'))
    live=bool(set(a.methods)&{'gpt_single','agent'})
    if live:load_existing_api_environment(a.credentials)
    ledger=AuthorizedExperimentLedger(a.ledger)
    before=compact_ledger(ledger.summary());rows=[];scenes={};consecutive_api_errors=0
    write(out/'manifest.json',{'schema':1,'dataset_sha256':hashlib.sha256((root/'tasks.json').read_bytes()).hexdigest(),
        'tasks':[t['id'] for t in selection],'methods':a.methods,'api_config':config,'namespace':a.namespace,
        'shard_index':a.shard_index,'shard_count':a.shard_count,
        'scope':'offline_language_grounding_and_planned_endpoint_not_physical_navigation',
        'label_status':'independent_protocol_geometry_silver_human_review_pending',
        'cache_budget_bytes':1048576,'ledger_before':before,'model_random_repeats':1,
        'measurement_note':'GPU unused; total latency includes network and CPU, cache replay identified separately'})
    started=time.perf_counter()
    try:
        for task in selection:
            sid=task['scene_id']
            if sid not in scenes:
                c=next(c for c in configs if c['id']==sid)
                bundle=MapBundle.load(c['bundle']);robot=RobotProfile(**json.loads(Path(c['robot_profile']).read_text()))
                scene_manifest=json.loads((root/sid/'manifest.json').read_text(encoding='utf-8'))
                if file_hash(root/sid/'manifest.json')!=provenance['scene_manifest_sha256'][sid] or bundle.fingerprint!=scene_manifest['map_hash'] or asdict(robot)!=scene_manifest['robot']:
                    raise ValueError('Scene/map/robot differs from frozen protocol')
                for artifact in ['oracle_masks.npz','grid.npz','tasks.json']:
                    if file_hash(root/sid/artifact)!=scene_manifest['files'][artifact]:raise ValueError('Frozen scene artifact changed: '+artifact)
                with np.load(root/sid/'grid.npz') as z:
                    grid=Grid(tuple(z['origin']),float(z['resolution']),z['supported'].copy(),z['static_blocked'].copy(),
                              str(z['floor']),float(z['z']),z['dynamic_blocked'].copy())
                with np.load(root/sid/'oracle_masks.npz') as z:oracle={k:z[k].copy() for k in z.files}
                scenes[sid]=(bundle,robot,grid,oracle)
            bundle,robot,grid,oracle=scenes[sid];start=grid.cell(task['start_xyyaw'][:2])
            frame={'kind':'start_view','yaw':task['start_xyyaw'][2],'pose':task['start_xyyaw']}
            for method in a.methods:
                # Every method begins cold with the same ordinary strong cache.
                init_began=time.perf_counter()
                compiler=OptimizedComparisonCompiler(bundle,robot,'memo',1048576)
                planner=RegionPlanner();client=TrackedGPTClient(a.cache,ledger,config,a.namespace)
                tools=SemanticNavigationTools(bundle,grid,compiler,planner,start)
                init_s=time.perf_counter()-init_began
                began=time.perf_counter();detail={};runtime='resolved'
                decision_s=None;diagnostic_s=0.
                try:
                    if method=='manual':
                        intent=GoalIntent(task['expected_status'],task['canonical_expression'],task['instruction'],source='protocol_structured_reference')
                    elif method=='rule':
                        ruleframe={'frame':'start_view','yaw':frame['yaw']} if any(s in task['instruction'] for s in ['起点朝向','起点','出发时']) else {'frame':'world'} if any(s in task['instruction'] for s in ['地图','坐标']) else None
                        intent=RuleParser().parse(task['instruction'],bundle,ruleframe)
                    elif method=='gpt_single':intent=single_parse(client,task['instruction'],bundle,frame,compiler.geometry)
                    elif method=='agent':
                        detail=BoundedSemanticAgent(client,timeout_s=300).run(task['instruction'],tools,frame)
                        decision_s=time.perf_counter()-began
                        runtime=detail['status']
                        intent=GoalIntent(**detail['intent']) if detail.get('intent') else GoalIntent(runtime,instruction=task['instruction'],source='agent')
                    else:raise ValueError('Unknown method')
                    region=plan=None
                    if intent.status=='resolved':
                        if method=='agent' and runtime in {'resolved','unreachable'}:
                            region,plan=tools.last,tools.last_plan
                        else:
                            diag_began=time.perf_counter()
                            region=compiler.compile(intent,grid,start);plan=planner.plan(grid,region,start)
                            if method=='agent':diagnostic_s=time.perf_counter()-diag_began
                    if method!='agent':runtime=intent.status
                except Exception as exc:
                    runtime='api_error' if client.events and client.events[-1]['status']=='error' else 'execution_error'
                    detail={'error_type':type(exc).__name__};intent=GoalIntent(runtime,source=method);region=plan=None
                elapsed=decision_s if decision_s is not None else time.perf_counter()-began
                scored=score(task,intent,region,plan,oracle,grid)
                # Diagnostic planning after Agent failure must not count as Agent completion.
                if method=='agent' and runtime!='resolved':
                    for metric in ['planned_goal_in_protocol_region','plan_found','plan_goal','planned_path_length_m','invalid_goal','false_execution']:
                        if metric in scored:scored['diagnostic_'+metric]=scored[metric]
                    scored['planned_goal_in_protocol_region']=False
                    scored['plan_found']=False;scored['plan_goal']=None;scored['planned_path_length_m']=None
                    scored['invalid_goal']=False;scored['false_execution']=False
                row={'id':task['id'],'scene_id':sid,'intent_id':task['intent_id'],'variant':task['variant'],
                     'group':task['group'],'method':method,'runtime_status':runtime,'intent':asdict(intent),
                     'elapsed_s':elapsed,'initialization_s':init_s,'postdecision_diagnostic_s':diagnostic_s,
                     'api_events':client.events,'details':detail,**scored}
                rows.append(row)
                with (out/'rows.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                if client.events:
                    consecutive_api_errors=consecutive_api_errors+1 if runtime=='api_error' else 0
                write(out/'status.json',{'state':'running','completed_method_tasks':len(rows),'planned_method_tasks':len(selection)*len(a.methods),'last_task':task['id'],'last_method':method,'last_status':runtime,'wall_s':time.perf_counter()-started})
                write(out/'partial-summary.json',summarize(rows))
                print(json.dumps({'task':task['id'],'method':method,'status':runtime,'semantic_correct':scored['semantic_decision_correct'],'elapsed_s':round(elapsed,2)}),flush=True)
                if consecutive_api_errors>=3:raise RuntimeError('Three consecutive provider errors; preserve partial run')
        write(out/'results.json',{'summary':summarize(rows),'rows':rows,'ledger_before':before,'ledger_after':compact_ledger(ledger.summary()),
             'wall_s':time.perf_counter()-started,'peak_rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024 if resource else None,
             'physical_tasks':0,'label_status':'protocol_silver_human_review_pending'})
        write(out/'status.json',{'state':'finished','failure':None,'method_tasks':len(rows),'wall_s':time.perf_counter()-started})
    except BaseException as exc:
        write(out/'status.json',{'state':'stopped','failure_type':type(exc).__name__,'completed_method_tasks':len(rows),'wall_s':time.perf_counter()-started})
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','output','api-config','ledger','cache']:p.add_argument('--'+name,required=True)
    p.add_argument('--credentials');p.add_argument('--scene');p.add_argument('--smoke',action='store_true')
    p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1)
    p.add_argument('--namespace',default='semantic-pilot-20261113-v1')
    p.add_argument('--methods',nargs='+',choices=['manual','rule','gpt_single','agent'],default=['manual','rule','gpt_single','agent'])
    main(p.parse_args())
