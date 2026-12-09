"""Run an explicit small manifest sequentially in ONE real Isaac environment."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import time
p=argparse.ArgumentParser(); p.add_argument('--bundle',required=True); p.add_argument('--usd',required=True)
p.add_argument('--cases',required=True); p.add_argument('--output',required=True)
p.add_argument('--robot',choices=['jetbot','go2'],required=True); p.add_argument('--checkpoint')
p.add_argument('--control-profile')
p.add_argument('--device',default='cuda:0'); p.add_argument('--seconds',type=float,default=90.)
p.add_argument('--mode',choices=['bbox','mesh','region_cache','index'],default='mesh'); p.add_argument('--video',action='store_true')
a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
cases=json.loads(Path(a.cases).read_text(encoding='utf-8'))['tasks']
if not cases: raise ValueError('No cases selected')
from mesh_semantic_nav.resources import ResourceMonitor
resources=ResourceMonitor()
from mesh_semantic_nav.runtime import launch_app
launcher=launch_app(a.device,cameras=a.video)
try:
    from mesh_semantic_nav.isaac_backend import JetbotAdapter,Go2Adapter
    from mesh_semantic_nav.bundle import MapBundle
    from mesh_semantic_nav.geometry import build_grid
    from mesh_semantic_nav.regions import RegionCompiler,CoordinateCompiler
    from mesh_semantic_nav.navigation import Navigator,save_run
    from mesh_semantic_nav.types import GoalIntent
    from mesh_semantic_nav.dynamics import DynamicEvent
    from mesh_semantic_nav.language import intent_from_record,RuleParser
    from mesh_semantic_nav.cli import source_fingerprint
    from mesh_semantic_nav.evaluation import score_physical_endpoint
    import numpy as np
    bundle=MapBundle.load(a.bundle)
    start=next(t['start'] for t in cases if 'start' in t)
    sim=JetbotAdapter(a.usd,launcher.app,initial_pose=start) if a.robot=='jetbot' else Go2Adapter(a.usd,a.checkpoint,launcher.app,device=launcher.effective_device,initial_pose=start)
    results=[]
    try:
        sim.reset(start)
        if a.control_profile:
            from mesh_semantic_nav.isaac_backend import apply_control_profile
            apply_control_profile(sim,a.control_profile)
        (out/'robot_profile.json').write_text(json.dumps(asdict(sim.profile),indent=2))
        (out/'profile_evidence.json').write_text(json.dumps(sim.profile_evidence,indent=2))
        floor_grids={}
        for case in cases:
            if case['class']=='negative_language':
                parsed=RuleParser().parse(case['instruction'],bundle,None)
                results.append({'task_id':case['id'],'status':parsed.status,'expected':case['expected'],'parser_correct':parsed.status==case['expected']})
                continue
            import copy
            floor=case.get('floor','0')
            if floor not in floor_grids:floor_grids[floor]=build_grid(bundle,floor,sim.profile,.05)
            grid=copy.deepcopy(floor_grids[floor])  # fresh dynamic evidence per task
            if 'goal' in case:
                compiler=CoordinateCompiler(case['goal']); intent=GoalIntent('resolved',{'coordinate':case['goal']},source='coordinate_diagnostic')
            else:
                compiler=RegionCompiler(bundle,sim.profile,a.mode=='index','bbox' if a.mode=='bbox' else 'mesh',
                    cache_policy='region' if a.mode=='region_cache' else None)
                intent=intent_from_record(case['gold_intent'],bundle)
            sim.configure_events([DynamicEvent(**e) for e in case.get('events',[])])
            if a.video: sim.enable_video(out/(case['id']+'.mp4'))
            result=Navigator(sim,grid,sim.profile,compiler,case.get('localization','oracle'),case.get('seed',0)).run(intent,case['start'],case.get('seconds',a.seconds))
            sim.close_video()
            metrics=sim.truth_metrics()
            if hasattr(compiler,'statistics'):result['compiler_statistics']=compiler.statistics()
            result['planning_statistics']={'selection_total_ms':sum(r.get('selection_ms',0.) for r in result['records']),
                'planning_total_ms':sum(r.get('planning_ms',0.) for r in result['records'])}
            result['condition']=case.get('condition','static')
            annotation=case.get('scoring_annotation',case.get('independent_annotation'))
            if annotation is not None and annotation.get('map_hash',bundle.fingerprint)!=bundle.fingerprint:
                raise ValueError('Scoring annotation map version differs')
            result['endpoint_score']=score_physical_endpoint(result,sim.truth_trajectory,case.get('goal'),annotation)
            # Scorer-only initialization audit; never feeds estimated localization.
            first=sim.truth_trajectory[0]['xyz'] if sim.truth_trajectory else None
            result['initialization_audit']={'requested_xy':case['start'][:2], 'first_measured_xyz':first,
                'displacement_m':float(np.linalg.norm(np.asarray(first[:2])-case['start'][:2])) if first else None,
                'includes_first_physics_step':True}
            save_run(out/case['id'],result,dict(case,method=a.mode,source_hash=source_fingerprint(),map_hash=bundle.fingerprint,robot_hash=sim.profile.fingerprint),metrics)
            (out/case['id']/'physical_trajectory.json').write_text(json.dumps(sim.truth_trajectory))
            results.append(dict(result,task_id=case['id'],task_class=case['class'],feasibility_verified=case.get('feasibility_verified',False),physical_metrics=metrics))
            (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps({'task':case['id'],'status':result['status'],'physical_path_m':metrics['actual_path_m']}),flush=True)
        (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    finally: sim.close()
except BaseException as exc:
    import traceback
    traceback.print_exc()
    (out/'failure.json').write_text(json.dumps({'type':type(exc).__name__,'message':str(exc)}))
    raise
finally:
    (out/'resources.json').write_text(json.dumps(resources.close(),indent=2))
    launcher.app.close()
