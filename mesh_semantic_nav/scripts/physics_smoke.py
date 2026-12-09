"""Single-GPU real-physics smoke; exports collider/trajectory evidence, not paper scores."""
import argparse
import json
from pathlib import Path
import time
import faulthandler
faulthandler.enable(); faulthandler.dump_traceback_later(60,repeat=True)
parser=argparse.ArgumentParser(); parser.add_argument('--robot',choices=['jetbot','go2'],required=True)
parser.add_argument('--output',required=True); parser.add_argument('--device',default='cuda:0')
parser.add_argument('--checkpoint'); parser.add_argument('--bundle'); parser.add_argument('--start',nargs=4,type=float,default=[-2.,-2.,0.,0.])
parser.add_argument('--no-video',action='store_true')
parser.add_argument('--linear-speed',type=float,default=.15);parser.add_argument('--angular-speed',type=float,default=.4)
a=parser.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
from mesh_semantic_nav.resources import ResourceMonitor
resources=ResourceMonitor()
from mesh_semantic_nav.runtime import launch_app
launcher=launch_app(a.device,cameras=not a.no_video)
print('SIMULATION_APP_READY',flush=True)
try:
    from mesh_semantic_nav.fixtures import room
    from mesh_semantic_nav.bundle import MapBundle
    from mesh_semantic_nav.usd_export import export_usd
    from mesh_semantic_nav.isaac_backend import JetbotAdapter,Go2Adapter
    from dataclasses import asdict
    bundle=MapBundle.load(a.bundle) if a.bundle else room()
    usd=export_usd(bundle,out/'scene.usda')
    sim=JetbotAdapter(usd,launcher.app,initial_pose=a.start) if a.robot=='jetbot' else Go2Adapter(usd,a.checkpoint,launcher.app,device=launcher.effective_device,initial_pose=a.start)
    try:
        obs=sim.reset(a.start); start=obs.oracle_pose.copy(); rows=[]; wall=time.perf_counter()
        if not a.no_video: sim.enable_video(out/'physics_smoke.mp4')
        for i in range(80):
            command=(a.linear_speed,0.) if i<40 else (0.,a.angular_speed)
            obs=sim.step(*command)
            rows.append({'time':obs.timestamp,'pose':obs.oracle_pose.tolist(),'command':command,'contacts':obs.contacts})
            if obs.contacts.get('fall') or obs.contacts.get('body_collision'): break
        result={'robot':a.robot,'start':start.tolist(),'end':obs.oracle_pose.tolist(),'records':rows,
                'wall_s':time.perf_counter()-wall,'physical_metrics':sim.truth_metrics(),'profile':asdict(sim.profile),
                'profile_evidence':sim.profile_evidence,'video_enabled':not a.no_video,'validation_kind':'physical_smoke_not_navigation_benchmark'}
        import numpy as np
        result['motion_accepted']=bool(len(rows)==80 and np.linalg.norm(np.asarray(rows[39]['pose'])[:2]-start[:2])>.25
            and abs(rows[-1]['pose'][2]-rows[39]['pose'][2])>.6
            and not any(r['contacts'].get('body_collision') or r['contacts'].get('fall') for r in rows))
        result['controller_debug']=getattr(sim,'controller_debug',[])
        if result['motion_accepted']:
            from mesh_semantic_nav.types import digest
            sim.profile.navigation_limits={'verified':True,'linear_min':a.linear_speed,'linear_max':a.linear_speed,
                'angular_max':a.angular_speed,'evidence_digest':digest(rows),'validation_scope':'one flat-room forward/turn smoke; not terrain certification'}
            result['profile']=asdict(sim.profile)
        (out/'result.json').write_text(json.dumps(result,indent=2))
        (out/'robot_profile.json').write_text(json.dumps(asdict(sim.profile),indent=2))
        print(json.dumps({'steps':len(rows),'start':start.tolist(),'end':obs.oracle_pose.tolist(),'contacts':obs.contacts}),flush=True)
    finally: sim.close()
except BaseException as exc:
    import traceback
    traceback.print_exc()
    (out/'failure.json').write_text(json.dumps({'type':type(exc).__name__,'message':str(exc)}))
    raise
finally:
    (out/'resources.json').write_text(json.dumps(resources.close(),indent=2))
    launcher.app.close()
