"""Paired offline replay and physics evaluation; scorer labels are never policy inputs."""
from dataclasses import asdict
from pathlib import Path
import json
import time
import numpy as np
import shapely
from shapely.geometry import shape
from .types import Observation,GoalIntent
from .dynamics import EvidenceMap
from .regions import RegionCompiler
from .planning import RegionPlanner

SCORING_PROTOCOL_VERSION = 2


def score_physical_endpoint(result,trajectory,coordinate=None,annotation=None,tolerance=.15):
    """Scorer-only endpoint check; never feeds the planner or changes its target.

    Semantic success is deliberately unscored without independently annotated GT.
    An estimated arrival is a controller outcome, not a verified physical success.
    """
    endpoint=np.asarray(trajectory[-1]['xyz']) if trajectory else None
    completed=result.get('status')=='arrived' and result.get('arrived') is True
    answer={'protocol_version':SCORING_PROTOCOL_VERSION,'controller_arrived':bool(result.get('arrived')),
            'completed_normally':completed,'physical_success':None,
            'semantic_success':None,'endpoint_xyz':None if endpoint is None else endpoint.tolist()}
    safe=(not result.get('body_collision_steps',0) and not result.get('falls',0)
          and result.get('status') not in {'wheel_foot_obstacle','body_collision','fall'})
    if endpoint is None:
        answer['score_status']='no_physical_trajectory'; return answer
    if coordinate is not None:
        distance=float(np.linalg.norm(endpoint[:2]-np.asarray(coordinate)[:2]))
        answer.update(endpoint_distance_m=distance,physical_success=bool(completed and safe and distance<=tolerance),
                      score_status='independent_coordinate',tolerance_m=tolerance)
    elif annotation is not None:
        if annotation.get('provenance') not in {'human_annotation','independent_analytic_fixture','assistant_reviewed_geometry'}:
            raise ValueError('Independent semantic annotation required')
        if annotation.get('provenance')!='independent_analytic_fixture' and (annotation.get('review_status')!='approved' or not annotation.get('reviewer') or not annotation.get('reviewed_at')):
            raise ValueError('Human annotation must be explicitly approved with reviewer and timestamp')
        from shapely.geometry import Point
        inside=shape(annotation['geometry']).covers(Point(*endpoint[:2]))
        floor_ok=abs(endpoint[2]-float(annotation['base_z']))<=float(annotation.get('z_tolerance',.15)) if 'base_z' in annotation else True
        answer.update(physical_success=bool(completed and safe and inside and floor_ok),semantic_success=bool(inside and floor_ok),
                      score_status='assistant_reviewed_geometry_only' if annotation.get('provenance')=='assistant_reviewed_geometry' else 'independent_semantic_annotation',
                      annotation_provenance=annotation['provenance'],annotation_id=annotation['id'])
    else:
        answer['score_status']='predicted_region_arrival_only_no_independent_semantic_GT'
    return answer


def region_score(region,grid,annotation):
    if annotation.get('provenance') not in {'human_annotation','independent_analytic_fixture','assistant_reviewed_geometry'}:
        raise ValueError('Independent annotated ground truth required; prediction-derived labels refused')
    if annotation.get('provenance')!='independent_analytic_fixture' and (annotation.get('review_status')!='approved' or not annotation.get('reviewer') or not annotation.get('reviewed_at')):
        raise ValueError('Unreviewed candidate regions cannot be scored as ground truth')
    gold=shape(annotation['geometry']); x,y=grid.centers(); truth=shapely.covers(gold,shapely.points(x,y))
    union=(region.semantic|truth).sum()
    return {'region_iou':float((region.semantic & truth).sum()/union) if union else 1.,
            'annotation_id':annotation['id'],'provenance':annotation['provenance']}


def replay(bundle,grid_factory,profile,intent,start,observations):
    """Same measured poses/ranges/deltas, same target reselection and planner."""
    results={}; masks={}
    for method,indexed in [('full_update',False),('dependency_update',True)]:
        grid=grid_factory(); evidence=EvidenceMap(grid,profile)
        compiler=RegionCompiler(bundle,profile,indexed); planner=RegionPlanner(); records=[]
        for record in observations:
            pose=np.asarray(record['pose_estimate']); data=dict(record['observation'])
            for name in ['scan_angles','scan_ranges']: data[name]=np.asarray(data[name])
            obs=Observation(**data)
            t=time.perf_counter(); delta=evidence.observe(obs,pose)
            compiler.invalidate(delta.entity_ids)
            region=compiler.compile(intent,grid,grid.cell(pose)); plan=planner.plan(grid,region,grid.cell(pose))
            records.append({'elapsed_ms':(time.perf_counter()-t)*1000,'status':region.status,
                'goal':plan.goal,'path_cells':len(plan.cells),'selection_ms':plan.selection_ms,'planning_ms':plan.planning_ms})
            masks.setdefault(method,[]).append((region.semantic.copy(),region.reachable.copy()))
        results[method]={'records':records,'cache_bytes':compiler.cache_bytes,'hits':compiler.hits,'misses':compiler.misses,
                         'geometry_evaluations':compiler.geometry.evaluations}
    equivalent=all(np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1]) for a,b in zip(masks['full_update'],masks['dependency_update']))
    if not equivalent: raise AssertionError('Indexed replay differs from exact baseline')
    return {'equivalent':equivalent,'methods':results}


def summarize_runs(results):
    groups={}
    for row in results:
        group=row['task_class']; groups.setdefault(group,[]).append(row)
    summary={}
    for group,rows in groups.items():
        eligible=[r for r in rows if r.get('feasibility_verified',False)]
        scored=[r for r in eligible if r.get('endpoint_score',{}).get('physical_success') is not None]
        successes=sum(r.get('endpoint_score',{}).get('physical_success') is True for r in scored)
        paths=[m['actual_path_m'] for r in rows if (m:=r.get('physical_metrics') or r.get('truth_metrics')) and 'actual_path_m' in m]
        summary[group]={'protocol_version':SCORING_PROTOCOL_VERSION,'tasks':len(rows),'eligible_verified':len(eligible),'scored_eligible':len(scored),'arrivals':successes,
            'predicted_region_completions':sum(r.get('status')=='arrived' and r.get('arrived') is True for r in rows),
            'success_rate':successes/len(scored) if scored and group!='truly_blocked' else None,
            'unsafe_release_count':sum(r.get('unsafe_release',False) for r in rows),
            'body_collisions':sum(r.get('body_collision_steps',0) for r in rows),
            'median_path_m':float(np.median(paths)) if paths else None}
    return summary


def run_manifest(manifest,run_one,output):
    """Explicit opt-in batch entry, preserving each result/config even on failure."""
    out=Path(output); out.mkdir(parents=True,exist_ok=False); rows=[]
    seen=set()
    for task in manifest['tasks']:
        if task['id'] in seen: raise ValueError('Duplicate task ID')
        seen.add(task['id']); started=time.perf_counter()
        try: result=run_one(task,out/task['id'])
        except Exception as e: result={'status':'runtime_error','error_type':type(e).__name__}
        result.update(task_id=task['id'],task_class=task['class'],feasibility_verified=task.get('feasibility_verified',False),wall_s=time.perf_counter()-started)
        rows.append(result)
        (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=summarize_runs(rows)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary
