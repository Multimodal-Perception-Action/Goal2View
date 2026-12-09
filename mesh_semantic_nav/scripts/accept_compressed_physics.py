"""Physical coordinate/semantic navigation using only serialized budget maps.

The policy never loads the full MapBundle. Isaac receives the separate USD for
physics/sensing; metadata, regions and planning all use the budget payload.
"""
import argparse,json,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--policies',required=True);p.add_argument('--usd',required=True)
p.add_argument('--cases',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:6')
a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
cases=json.loads(Path(a.cases).read_text())['tasks']
from mesh_semantic_nav.resources import ResourceMonitor
from mesh_semantic_nav.runtime import launch_app
monitor=ResourceMonitor();launcher=launch_app(a.device,cameras=False)
try:
    from mesh_semantic_nav.isaac_backend import JetbotAdapter
    from mesh_semantic_nav.compression import load_policy
    from mesh_semantic_nav.navigation import Navigator,save_run
    from mesh_semantic_nav.regions import CoordinateCompiler
    from mesh_semantic_nav.language import intent_from_record
    from mesh_semantic_nav.types import GoalIntent
    from mesh_semantic_nav.evaluation import score_physical_endpoint
    sim=JetbotAdapter(a.usd,launcher.app,initial_pose=cases[0]['start']);rows=[]
    try:
        sim.reset(cases[0]['start']);measured=sim.profile
        for path in sorted(Path(a.policies).glob('policy-*.msn')):
            for case in cases:
                bundle,grid,profile,compiler=load_policy(path,True)
                if any(getattr(profile,k)!=getattr(measured,k) for k in ['model_hash','controller_hash']):raise ValueError('Robot provenance mismatch')
                if profile.radius+1e-4<measured.radius or profile.height+1e-4<measured.height:raise ValueError('Unsafe budgeted envelope')
                sim.profile=profile
                if 'goal' in case:
                    compiler=CoordinateCompiler(case['goal']);intent=GoalIntent('resolved',{'coordinate':case['goal']})
                else:intent=intent_from_record(case['gold_intent'],bundle)
                result=Navigator(sim,grid,profile,compiler).run(intent,case['start'],case.get('seconds',50))
                result['endpoint_score']=score_physical_endpoint(result,sim.truth_trajectory,case.get('goal'))
                name=path.stem+'-'+case['id'];metrics=sim.truth_metrics()
                save_run(out/name,result,{'policy_file':path.name,'policy_bytes':path.stat().st_size,'policy_hash':bundle.fingerprint,'case':case},metrics)
                (out/name/'physical_trajectory.json').write_text(json.dumps(sim.truth_trajectory))
                rows.append(dict(result,policy=path.name,task_id=case['id'],physical_metrics=metrics))
                (out/'results.json').write_text(json.dumps(rows,indent=2));print(json.dumps({'policy':path.name,'status':result['status']}),flush=True)
    finally:sim.close()
except BaseException as exc:
    traceback.print_exc();(out/'failure.json').write_text(json.dumps({'type':type(exc).__name__,'message':str(exc)}));raise
finally:
    (out/'resources.json').write_text(json.dumps(monitor.close(),indent=2));launcher.app.close()
