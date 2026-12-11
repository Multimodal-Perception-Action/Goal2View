"""Physical connection calibration plus full-route execution in one environment."""
import argparse,json,traceback,time
from dataclasses import asdict
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--robot',choices=['jetbot','go2'],required=True)
p.add_argument('--checkpoint');p.add_argument('--device',default='cuda:6');p.add_argument('--output',required=True)
p.add_argument('--reuse-calibration')
p.add_argument('--control-profile')
a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
from mesh_semantic_nav.runtime import launch_app
from mesh_semantic_nav.resources import ResourceMonitor
monitor=ResourceMonitor();launcher=launch_app(a.device,cameras=False)
try:
    from mesh_semantic_nav.fixtures import two_floor
    from mesh_semantic_nav.usd_export import export_usd
    from mesh_semantic_nav.isaac_backend import JetbotAdapter,Go2Adapter
    from mesh_semantic_nav.calibration import calibrate
    from mesh_semantic_nav.geometry import build_grid
    from mesh_semantic_nav.regions import RegionCompiler
    from mesh_semantic_nav.types import GoalIntent
    from mesh_semantic_nav.route_execution import MultiFloorExecutor
    bundle=two_floor();original_hash=bundle.fingerprint;bundle.save(out/'map');usd=export_usd(bundle,out/'scene.usdc')
    start=[-2.,-2.75,0.,0.]
    sim=JetbotAdapter(usd,launcher.app,initial_pose=start) if a.robot=='jetbot' else Go2Adapter(usd,a.checkpoint,launcher.app,device=a.device,initial_pose=start)
    try:
        sim.reset(start);records=[]
        if a.control_profile:
            from mesh_semantic_nav.isaac_backend import apply_control_profile
            apply_control_profile(sim,a.control_profile)
        if a.reuse_calibration:
            from mesh_semantic_nav.bundle import MapBundle
            previous=Path(a.reuse_calibration);prior_profile=json.loads((previous/'robot_profile.json').read_text())
            if MapBundle.load(previous/'map').fingerprint!=bundle.fingerprint or any(prior_profile[k]!=getattr(sim.profile,k) for k in ['model_hash','controller_hash']):
                raise ValueError('Prior physical calibration uses a different scene/model/controller')
        for link in bundle.connections:
            t=time.perf_counter()
            if a.reuse_calibration:
                from mesh_semantic_nav.multifloor import record_capability
                from mesh_semantic_nav.bundle import file_hash
                path=previous/(link.id+'.json');record=json.loads(path.read_text())
                link.verified=record_capability(sim.profile,link.kind,record['trials'],link.requirements)
                record['reused_physical_evidence_sha256']=file_hash(path)
            else:record=calibrate(sim,link,repetitions=1)
            record.update(connection=asdict(link),wall_s=time.perf_counter()-t)
            (out/(link.id+'.json')).write_text(json.dumps(record,indent=2));records.append(record)
            print(json.dumps({'connection':link.id,'verified':record['verified'],'statuses':[r['status'] for r in record['trials']]}),flush=True)
        (out/'robot_profile.json').write_text(json.dumps(asdict(sim.profile),indent=2))
        (out/'capabilities').mkdir()
        for link,record in zip(bundle.connections,records):
            evidence=dict(record,map_hash=original_hash,model_hash=sim.profile.model_hash,controller_hash=sim.profile.controller_hash,profile=asdict(sim.profile))
            (out/'capabilities'/(link.id+'.json')).write_text(json.dumps(evidence))
        if any(c.verified and c.kind=='elevator' for c in bundle.connections) and sim.elevator is None:sim.install_elevator()
        grids={f.id:build_grid(bundle,f.id,sim.profile,.05) for f in bundle.floors}
        compilers={f:RegionCompiler(bundle,sim.profile,True) for f in grids}
        intent=GoalIntent('resolved',{'op':'near','anchors':['desk'],'floor':'1'},instruction='去二楼前台附近',source='fixture_manual')
        result=MultiFloorExecutor(sim,bundle,sim.profile,grids,compilers).run(intent,start,'0','1',180.)
        (out/'full_route.json').write_text(json.dumps(result,indent=2))
        (out/'trajectory.json').write_text(json.dumps(sim.truth_trajectory))
        (out/'physics_metrics.json').write_text(json.dumps(sim.truth_metrics()))
        print(json.dumps({'full_route_status':result.get('status')}),flush=True)
    finally:sim.close()
except BaseException as exc:
    traceback.print_exc();(out/'failure.json').write_text(json.dumps({'type':type(exc).__name__,'message':str(exc)}));raise
finally:
    (out/'resources.json').write_text(json.dumps(monitor.close(),indent=2));launcher.app.close()
