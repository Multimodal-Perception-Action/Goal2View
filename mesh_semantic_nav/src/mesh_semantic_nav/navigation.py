"""Physical control loop. No root-pose writes, event lookahead, or GT accessibility."""
from dataclasses import asdict
from pathlib import Path
import json
import math
import time
import numpy as np
from .dynamics import EvidenceMap, Breadcrumbs
from .geometry import segment_free
from .localization import Localization, SensorNoise, wrap
from .planning import RegionPlanner
from .update_gate import EffectiveUpdateGate
from .types import digest


class Navigator:
    def __init__(self, simulator, grid, robot, compiler, localization='oracle', seed=0, update_policy='effective',
                 *, revalidation=None, pose_provider=None, visibility=None):
        self.simulator, self.grid, self.robot, self.compiler = simulator, grid, robot, compiler
        self.localization_mode = localization; self.seed = seed
        if robot.name=='go2' and not robot.navigation_limits.get('verified'):
            raise ValueError('Go2 navigation requires a measured control profile; low-speed commands may be ineffective')
        self.evidence = EvidenceMap(grid,robot); self.breadcrumbs = Breadcrumbs()
        self.planner = RegionPlanner(); self.records=[]
        if update_policy not in {'overlay','effective'}:raise ValueError('Unknown update policy')
        self.update_policy=update_policy;self.update_gate=EffectiveUpdateGate()
        self.revalidation,self.pose_provider,self.visibility=revalidation,pose_provider,visibility

    def run(self, intent, initial_pose, max_seconds=120., max_stall=12., reset=True):
        obs = self.simulator.reset(initial_pose) if reset else self.simulator.observe()
        drive=self.robot.drive_geometry
        estimator = Localization(self.grid,initial_pose[:3],wheel_radius=drive.get('wheel_radius_m',.03),
            wheel_base=drive.get('wheel_base_m',.1125),match=self.localization_mode=='scan_match')
        noise = SensorNoise(self.seed)
        from .revalidation import RouteProgress
        progress=RouteProgress()
        route = None; waypoint_index=0; region=None; retreat_goal=None
        recovery_started=None; recovery_compute_ms=0.; pending_recovery=None; waits=0; last_progress=obs.timestamp; last_progress_xy=np.asarray(initial_pose[:2])
        starting_time=obs.timestamp; started=time.perf_counter(); status='timeout'; recoveries=[]
        collisions=falls=dangerous=0; estimated_path_length=0.; last_pose=None; command=(0.,0.)
        while obs.timestamp-starting_time < max_seconds:
            cycle_started=time.perf_counter()
            if self.pose_provider is not None:
                estimated = self.pose_provider.update(obs, expected_floor=self.grid.floor)
                pose,localization_status=estimated.xy_yaw,estimated.status
                if estimated.floor != self.grid.floor or localization_status == 'ambiguous':
                    localization_status='lost'
            elif self.localization_mode=='oracle':
                if obs.oracle_pose is None: raise ValueError('Oracle condition requires explicit simulator pose')
                pose=obs.oracle_pose.copy(); localization_status='oracle'
            else:
                sensed=noise.apply(obs); pose=estimator.update(sensed); localization_status=estimator.status
                obs=sensed
            record={'time':obs.timestamp,'pose_estimate':pose.tolist(),'command':(0.,0.),'map_version':self.grid.version,
                    'localization':localization_status,'contacts':obs.contacts,'retreat':retreat_goal is not None,
                    'observation':{'timestamp':obs.timestamp,'wheel_rates':obs.wheel_rates,'imu_yaw_rate':obs.imu_yaw_rate,
                        'scan_angles':obs.scan_angles.tolist(),'scan_ranges':obs.scan_ranges.tolist(),
                        'scan_max_range':obs.scan_max_range,'contacts':obs.contacts,
                        'body_velocity':obs.body_velocity.tolist() if obs.body_velocity is not None else None}}
            self.records.append(record)
            if len(self.records)%100==0:
                print(json.dumps({'navigation_progress_s':obs.timestamp-starting_time,'pose':pose.tolist(),
                                  'cycles':len(self.records),'recoveries':len(recoveries)}),flush=True)
            if pending_recovery is not None and np.linalg.norm(pose[:2]-pending_recovery['ready_pose'])>.04:
                pending_recovery.pop('ready_pose')
                pending_recovery['execution_s']=obs.timestamp-recovery_started
                recoveries.append(pending_recovery); pending_recovery=None
                recovery_started=None; recovery_compute_ms=0.; waits=0
            if last_pose is not None: estimated_path_length+=float(np.linalg.norm(pose[:2]-last_pose[:2]))
            last_pose=pose.copy(); self.breadcrumbs.add(pose[:2])
            collisions+=int(bool(obs.contacts.get('body_collision'))); falls+=int(bool(obs.contacts.get('fall')))
            if falls: status='fall'; break
            if obs.contacts.get('body_collision'): status='body_collision'; break
            if obs.contacts.get('wheel_foot_obstacle'): status='wheel_foot_obstacle'; break
            if localization_status=='lost':
                command=(0.,0.); obs=self.simulator.step(*command)
                status='localization_lost'; break
            update=self.evidence.observe(obs,pose)
            if update.entity_ids: self.compiler.invalidate(update.entity_ids)
            if route is not None and update.cells and recovery_started is None:
                remaining=route.cells[max(0,waypoint_index-1):]
                if any(not self.grid.free[cell] for cell in remaining):
                    recovery_started=obs.timestamp; recovery_compute_ms=0.
            start=self.grid.cell(pose)
            context=self.compiler.key(intent.expression,self.grid) if hasattr(self.compiler,'key') else digest([intent.expression,self.robot.fingerprint])
            decision=self.update_gate.decide(self.grid,start,context,bool(update.cells),update.entity_ids)
            refresh=decision['refresh_region'] if self.update_policy=='effective' else bool(update.cells)
            replan=decision['replan'] if self.update_policy=='effective' else bool(update.cells)
            record['update_decision']=dict(decision,policy=self.update_policy)
            compile_started=time.perf_counter()
            if region is None or refresh:
                if self.revalidation is not None:
                    region=self.revalidation.compile(self.compiler,self.grid,start,intent,self.visibility)
                else:
                    region=self.compiler.compile(intent,self.grid,start)
                    if self.visibility is not None:
                        self.visibility.restrict(self.compiler.bundle,region,self.grid)
            compile_ms=(time.perf_counter()-compile_started)*1000
            record['region_compile_ms']=compile_ms; record['map_version']=self.grid.version
            valid_start=0<=start[0]<self.grid.free.shape[0] and 0<=start[1]<self.grid.free.shape[1]
            candidate=valid_start and region.standable[start]
            at_goal = candidate and (not hasattr(self.compiler,'contains_pose') or self.compiler.contains_pose(pose))
            view_heading, facing = (self.visibility.at_pose(self.compiler.bundle,pose,self.grid.z)
                                    if at_goal and self.visibility else (None,True))
            pending = self.revalidation is not None and getattr(obs,'rgbd',None) is not None and self.revalidation.has_semantic_trigger(
                obs,pose,self.compiler,intent,self.grid.floor)
            if at_goal and facing and not pending and (self.revalidation is None or self.revalidation.active is None):
                status='arrived'; break
            if np.linalg.norm(pose[:2]-last_progress_xy)>.06:
                last_progress=obs.timestamp; last_progress_xy=pose[:2].copy()
            if obs.timestamp-last_progress > max_stall: status='no_progress'; break
            if not valid_start: status='outside_map'; break
            if not self.grid.free[start] and retreat_goal is None:
                if recovery_started is None: recovery_started=obs.timestamp
                retreat_goal=self.breadcrumbs.retreat(pose[:2],self.grid,obs,pose[2],self.robot)
                if retreat_goal is None:
                    if waits>=30: status='blocked_start'; break
                    recovery_compute_ms+=(time.perf_counter()-cycle_started)*1000
                    waits+=1; obs=self.simulator.step(0.,0.); continue
            check_path = check_heading = None
            if self.revalidation is not None and retreat_goal is None and self.grid.free[start]:
                # A changed route or a pending task-relevant semantic observation starts recovery.
                route_blocked=route is not None and any(not self.grid.free[cell] for cell in
                                                        route.cells[max(0,waypoint_index-1):])
                trigger=bool(route_blocked or not region.reachable.any() or pending)
                check,change=self.revalidation.tick(self.grid,start,pose,intent,route,self.compiler,obs,trigger,self.evidence)
                if change and change.entity_ids:
                    self.compiler.invalidate(change.entity_ids)
                    self.grid.entity_blocked=self.revalidation.movable_mask(self.compiler.bundle,self.grid,self.robot)
                    self.grid.version += 1
                    region=route=None
                    self.update_gate.plan_dirty=True
                    record['entity_revision']=change.entity_ids
                    obs=self.simulator.step(0.,0.)
                    continue
                if check is not None:
                    check_path,check_heading=check
            record['progress']=progress.observe(pose,waypoint_index,track=retreat_goal is None and check_path is None)
            if retreat_goal is not None:
                delta=retreat_goal-pose[:2]
                if np.linalg.norm(delta)<.06:
                    retreat_goal=None; route=None; waits=0
                    continue
                # Reverse only when rear direction aligns; turn in place otherwise.
                error=wrap(math.atan2(delta[1],delta[0])-pose[2]-math.pi)
                command=(-.08 if abs(error)<.25 else 0.,float(np.clip(2*error,-.5,.5)))
            elif check_path is not None:
                if check_heading is not None:
                    command=(0.,float(np.clip(2*wrap(check_heading-pose[2]),-.6,.6)))
                else:
                    next_cell=check_path[min(1,len(check_path)-1)]
                    delta=np.asarray(self.grid.xy(next_cell))-pose[:2]
                    error=wrap(math.atan2(delta[1],delta[0])-pose[2])
                    command=(min(.16,2*np.linalg.norm(delta))*max(0.,math.cos(error)) if abs(error)<.65 else 0.,
                             float(np.clip(2*error,-.6,.6)))
            elif at_goal and view_heading is not None:
                command=(0.,float(np.clip(2*wrap(view_heading-pose[2]),-.6,.6)))
            else:
                invalid=route is None or replan or not route.cells
                if invalid:
                    begin=time.perf_counter(); route=self.planner.plan(self.grid,region,start); waypoint_index=0
                    self.update_gate.planned(start)
                    progress.set_route(route)
                    record.update(selection_ms=route.selection_ms,planning_ms=route.planning_ms,
                                  selected_goal=route.goal,planner_reinitialized=route.reinitialized)
                    if not route.cells:
                        if waits>=30: status='no_known_route'; break
                        if recovery_started is None: recovery_started=obs.timestamp
                        recovery_compute_ms+=(time.perf_counter()-cycle_started)*1000
                        waits+=1; obs=self.simulator.step(0.,0.); continue
                    # Preserve the first ready pose. Replacing it on every new
                    # scan prevented measuring resumption under continual updates.
                    if recovery_started is not None and pending_recovery is None:
                        pending_recovery={'calculation_ms':recovery_compute_ms+(time.perf_counter()-cycle_started)*1000,
                                          'planning_ready_s':obs.timestamp-recovery_started,'ready_pose':pose[:2].copy(),
                                          'selection_ms':route.selection_ms,'planning_ms':route.planning_ms}
                points=np.asarray(route.waypoints)
                while waypoint_index<len(points)-1 and np.linalg.norm(points[waypoint_index]-pose[:2])<.12: waypoint_index+=1
                # Lookahead cannot skip a corner across an obstacle.
                target=points[waypoint_index]
                lookahead=12 if self.robot.name=='go2' else 6
                for j in range(waypoint_index+1,min(waypoint_index+lookahead+1,len(points))):
                    if segment_free(self.grid,pose[:2],points[j]): target=points[j]
                    else: break
                delta=target-pose[:2]; error=wrap(math.atan2(delta[1],delta[0])-pose[2])
                speed=min(.22,.8*np.linalg.norm(delta))*max(0.,math.cos(error)) if abs(error)<.65 else 0.
                limit=self.robot.navigation_limits
                if self.robot.name=='go2' and speed:
                    speed=float(np.clip(speed,limit['linear_min'],limit['linear_max']))
                yaw_max=float(limit.get('angular_max',.8))
                command=(speed,float(np.clip(2.*error,-yaw_max,yaw_max)))
            # Direct range guard; stale global maps never authorize a close obstacle.
            v,w=command
            heading=0. if v>=0 else math.pi
            cone=np.abs(np.arctan2(np.sin(obs.scan_angles-heading),np.cos(obs.scan_angles-heading)))<.3
            clearance=self.robot.radius+self.robot.margin+abs(v)*.2+v*v/(2*.5)
            if v and cone.any() and np.min(obs.scan_ranges[cone])<clearance:
                dangerous+=1; command=(0.,0.); route=None
                if recovery_started is None: recovery_started=obs.timestamp
            record.update(command=command,retreat=retreat_goal is not None,cpu_cycle_ms=(time.perf_counter()-cycle_started)*1000)
            if recovery_started is not None: recovery_compute_ms+=(time.perf_counter()-cycle_started)*1000
            obs=self.simulator.step(*command)
        stopped=self.simulator.step(0.,0.)
        if stopped.contacts.get('fall'):
            falls+=1;status='fall'
        elif stopped.contacts.get('body_collision'):
            collisions+=1;status='body_collision'
        elif stopped.contacts.get('wheel_foot_obstacle'):
            status='wheel_foot_obstacle'
        return {'status':status,'arrived':status=='arrived','elapsed_sim_s':obs.timestamp-starting_time,
                'wall_s':time.perf_counter()-started,'estimated_path_m':estimated_path_length,
                'body_collision_steps':collisions,'falls':falls,'dangerous_commands_rejected':dangerous,
                'recoveries':recoveries,'planner_rebuilds':self.planner.rebuilds,
                'unfinished_recovery':None if recovery_started is None else {'elapsed_s':obs.timestamp-recovery_started,
                    'calculation_ms':recovery_compute_ms,'censored':True},
                'localization_condition':self.localization_mode,'update_policy':self.update_policy,
                'update_statistics':self.update_gate.statistics(),'records':self.records,
                **({'revalidation':self.revalidation.log,
                    'map_revisions':[asdict(x) for x in self.revalidation.revisions]} if self.revalidation else {})}


def save_run(directory,result,config,truth_metrics=None):
    p=Path(directory); p.mkdir(parents=True,exist_ok=False)
    records=result.pop('records',[])
    (p/'trajectory.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    (p/'result.json').write_text(json.dumps(dict(result,truth_metrics=truth_metrics),ensure_ascii=False,indent=2),encoding='utf-8')
    (p/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
