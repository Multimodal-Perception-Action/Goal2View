"""Measured traversability trials. Policy weights stay frozen and failures remain failures."""
import math
import numpy as np
from .localization import wrap
from .multifloor import record_capability


def traverse(sim,link,forward=True,timeout=120.,speed=None):
    speed=float(sim.profile.navigation_limits.get('linear_min',.15)) if speed is None else speed
    if link.kind=='stairs' and sim.profile.name=='jetbot':
        return {'arrived':False,'status':'robot_type_rejects_stairs','physical_steps':0}
    start=np.asarray(link.entry if forward else link.exit)
    target=np.asarray(link.exit if forward else link.entry)
    yaw=math.atan2(target[1]-start[1],target[0]-start[0])
    obs=sim.reset([start[0],start[1],yaw,start[2]])
    if obs.oracle_pose is None: raise ValueError('Controller calibration explicitly requires scorer truth pose')
    if link.kind=='elevator':
        if sim.elevator is None: sim.install_elevator(lower=min(start[2],target[2]),upper=max(start[2],target[2]))
        sim.elevator.request(float(target[2]),obs.timestamp)
    origin_time=obs.timestamp; rows=[]; status='timeout'
    while obs.timestamp-origin_time<timeout:
        if obs.contacts.get('fall'): status='fall'; break
        if obs.contacts.get('body_collision'): status='body_collision'; break
        pose=obs.oracle_pose
        phase=sim.elevator.state.phase if link.kind=='elevator' else None
        local_target=sim.elevator_center if phase=='entering' else target[:2]
        delta=local_target-pose[:2]
        if phase in {'waiting','opening','closing','moving','arrival_opening'}: command=(0.,0.)
        elif phase in {'timeout','safety_stop'}: status=phase; break
        else:
            if np.linalg.norm(delta)<.1 and (link.kind!='elevator' or phase in {'leaving','complete'}):
                # Vertical success is independently checked from actual physics trajectory.
                if sim.truth_trajectory:
                    z=sim.truth_trajectory[-1]['xyz'][2]
                    base_offset=sim.profile_evidence['nominal_base_ground_offset']
                    if abs(z-(target[2]+base_offset))<.2: status='arrived'; break
                if link.kind!='elevator': status='wrong_height'; break
            if phase=='entering' and np.linalg.norm(delta)<.08: command=(0.,0.)
            else:
                error=wrap(math.atan2(delta[1],delta[0])-pose[2])
                command=(speed if abs(error)<.4 else 0.,float(np.clip(2*error,-.6,.6)))
        obs=sim.step(*command)
        rows.append({'time':obs.timestamp,'pose':obs.oracle_pose.tolist(),'contacts':obs.contacts,'phase':phase,'command':command})
    sim.step(0.,0.)
    return {'arrived':status=='arrived','status':status,'fall':status=='fall','body_collision':status=='body_collision',
            'physical_steps':len(rows),'root_pose_writes_after_reset':sim.truth_metrics()['root_pose_writes_after_reset'],
            'forward':forward,'records':rows}


def calibrate(sim,link,repetitions=2):
    trials=[]
    for _ in range(repetitions):
        for forward in [True,False]:
            trial=traverse(sim,link,forward); trials.append(trial)
            trial['physics_metrics']=sim.truth_metrics()
            if not trial['arrived']:
                link.verified=False; record_capability(sim.profile,link.kind,trials,link.requirements)
                return {'verified':False,'trials':trials}
    passed=record_capability(sim.profile,link.kind,trials,link.requirements); link.verified=passed
    return {'verified':passed,'trials':trials}
