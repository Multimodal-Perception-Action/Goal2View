"""Jetbot ability calibration on a gentle grade; NOT a building-floor benchmark."""
import argparse,json,traceback,math
from pathlib import Path
from dataclasses import asdict
p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:6');p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
from mesh_semantic_nav.runtime import launch_app
from mesh_semantic_nav.resources import ResourceMonitor
monitor=ResourceMonitor();launcher=launch_app(a.device,cameras=False)
try:
    from mesh_semantic_nav.fixtures import MeshBuilder
    from mesh_semantic_nav.types import Floor,Connection
    from mesh_semantic_nav.usd_export import export_usd
    from mesh_semantic_nav.isaac_backend import JetbotAdapter
    from mesh_semantic_nav.calibration import calibrate
    b=MeshBuilder();b.box('lower',[-1,0,-.05],[2,2,.1]);b.ramp('grade',0,2,-1,1,0,.05);b.box('upper',[3,0,0],[2,2,.1])
    link=Connection('gentle_grade','ramp','0','1',[-.5,0,0],[2.5,0,.05],{'slope_deg':math.degrees(math.atan(.025))},['grade'])
    bundle=b.bundle([Floor('0',0,['lower']),Floor('1',.05,['upper'])],[link]);bundle.save(out/'map');usd=export_usd(bundle,out/'scene.usdc')
    sim=JetbotAdapter(usd,launcher.app,initial_pose=[-.5,0,0,0])
    try:
        sim.reset([-.5,0,0,0]);result=calibrate(sim,link,repetitions=2)
        result['validation_kind']='measured_gentle_grade_controller_calibration_not_real_multifloor_navigation'
        result['slope_deg']=link.requirements['slope_deg']
        (out/'result.json').write_text(json.dumps(result,indent=2));(out/'robot_profile.json').write_text(json.dumps(asdict(sim.profile),indent=2))
        print(json.dumps({'verified':result['verified'],'statuses':[x['status'] for x in result['trials']]}),flush=True)
    finally:sim.close()
except BaseException as exc:
    traceback.print_exc();(out/'failure.json').write_text(json.dumps({'type':type(exc).__name__,'message':str(exc)}));raise
finally:
    (out/'resources.json').write_text(json.dumps(monitor.close(),indent=2));launcher.app.close()
