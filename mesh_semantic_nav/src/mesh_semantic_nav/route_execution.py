"""Execute a whole multi-floor route without reinitializing the robot between legs."""
import math
import numpy as np
from .types import GoalIntent
from .regions import CoordinateCompiler
from .navigation import Navigator
from .localization import wrap
from .multifloor import grounded_floor_route


class MultiFloorExecutor:
    def __init__(self,simulator,bundle,profile,grids,compilers,*,pose_provider=None,revalidation=None,visibility=None):
        self.sim,self.bundle,self.profile=simulator,bundle,profile
        self.grids,self.compilers=grids,compilers
        self.pose_provider,self.revalidation,self.visibility=pose_provider,revalidation,visibility

    def estimated_pose(self,observation,floor):
        if self.pose_provider is None:
            return observation.oracle_pose
        fix=self.pose_provider.update(observation,expected_floor=floor)
        return fix.xy_yaw if fix.floor==floor and fix.status in {'tracking','verified','prior'} else None

    def follow_connection(self,link,forward,timeout=90.):
        """Controller test/route execution, gated before entry. No pose setters."""
        if not link.verified or not self.profile.allows(link.kind,link.requirements):
            return {'status':'capability_rejected','arrived':False}
        if link.kind=='stairs' and self.profile.name=='jetbot': return {'status':'capability_rejected','arrived':False}
        target=np.asarray(link.exit if forward else link.entry)
        observation=self.sim.observe(); started=observation.timestamp
        source_floor=link.from_floor if forward else link.to_floor
        target_floor=link.to_floor if forward else link.from_floor
        if self.pose_provider is None and observation.oracle_pose is None:
            # Multi-floor height localization must be supplied by a calibrated
            # localization adapter, never silently inferred from true pose.
            return {'status':'multifloor_pose_adapter_required','arrived':False}
        if link.kind=='elevator':
            if self.sim.elevator is None: return {'status':'elevator_unavailable','arrived':False}
            self.sim.elevator.request(float(target[2]),observation.timestamp)
        history=[]; landing_wait=None
        while observation.timestamp-started<timeout:
            phase=self.sim.elevator.state.phase if link.kind=='elevator' else None
            pose=observation.oracle_pose
            floor_confirmed=False
            if self.pose_provider is not None:
                on_arrival=phase in {'leaving','complete'} or (phase is None and len(history)>0)
                fix=self.pose_provider.update(observation, expected_floor=target_floor if on_arrival else source_floor,
                                              in_transit=phase in {'closing','moving','arrival_opening'})
                pose=fix.xy_yaw
                floor_confirmed=fix.floor==target_floor and fix.status=='verified'
                if fix.status in {'lost','ambiguous'} and phase not in {'leaving','complete'}:
                    self.sim.step(0.,0.)
                    return {'status':'localization_lost','arrived':False,'history':history}
            if observation.contacts.get('fall') or observation.contacts.get('body_collision'):
                return {'status':'unsafe_contact','arrived':False,'fall':observation.contacts.get('fall'),'body_collision':observation.contacts.get('body_collision')}
            if phase in {'waiting','opening','closing','moving','arrival_opening'}: command=(0.,0.)
            elif phase in {'timeout','safety_stop'}: return {'status':phase,'arrived':False}
            else:
                local_target=self.sim.elevator_center if phase=='entering' else target[:2]
                delta=local_target-pose[:2]; distance=np.linalg.norm(delta)
                if phase!='entering' and distance<.12:
                    if self.pose_provider is None:
                        if not self.sim.truth_trajectory: return {'status':'missing_height_evidence','arrived':False}
                        z=self.sim.truth_trajectory[-1]['xyz'][2]
                        if abs(z-target[2]-self.sim.profile_evidence['nominal_base_ground_offset'])>.2:
                            return {'status':'wrong_height','arrived':False}
                    if self.pose_provider is None or floor_confirmed:
                        self.sim.step(0.,0.)
                        return {'status':'arrived','arrived':True,'physical_steps':len(history),'root_pose_writes_after_reset':0,
                                'history':history, 'floor_confirmed':target_floor}
                    if landing_wait is None:
                        landing_wait=observation.timestamp
                    elif observation.timestamp-landing_wait>5.:
                        self.sim.step(0.,0.)
                        return {'status':'unconfirmed_floor','arrived':False,'history':history}
                    command=(0.,0.)
                elif phase=='entering' and distance<.08: command=(0.,0.)
                else:
                    error=wrap(math.atan2(delta[1],delta[0])-pose[2])
                    speed=float(self.profile.navigation_limits.get('linear_min',.12))
                    command=(speed if abs(error)<.4 else 0.,float(np.clip(error*2,-.8,.8)))
            # A stair/ramp profile was calibrated physically. The floor-level
            # range cone cannot reject all risers, so collision/fall feedback
            # remains active and capability validation is mandatory.
            if observation.contacts.get('wheel_foot_obstacle'):
                self.sim.step(0.,0.)
                return {'status':'wheel_foot_obstacle','arrived':False,'history':history}
            observation=self.sim.step(*command)
            history.append({'time':observation.timestamp,'pose':pose.tolist(),'command':command,'elevator_phase':phase,
                            'localization':fix.status if self.pose_provider else 'oracle',
                            'floor_observed':fix.floor if self.pose_provider else None})
        self.sim.step(0.,0.); return {'status':'unconfirmed_floor_or_timeout' if self.pose_provider else 'timeout',
                                     'arrived':False,'history':history}

    def run(self,intent,start_pose,start_floor,goal_floor,timeout=180.):
        goal_region=self.compilers[goal_floor].compile(intent,self.grids[goal_floor],(-1,-1))
        links,total_cost=grounded_floor_route(self.bundle,self.profile,self.grids,start_floor,start_pose[:2],goal_floor,goal_region.standable)
        if links is None: return {'status':'no_verified_cross_floor_route','arrived':False}
        initial=self.sim.reset(start_pose);route_started=initial.timestamp;segments=[]; current_floor=start_floor
        unavailable=set();completed_links=[];route_updates=[];remaining_links=list(links)
        def remaining():return max(0.,timeout-(self.sim.observe().timestamp-route_started))
        while remaining_links:
            link_id,forward=remaining_links.pop(0)
            link=next(c for c in self.bundle.connections if c.id==link_id)
            entry=link.entry if forward else link.exit
            pose=self.estimated_pose(self.sim.observe(),current_floor)
            if pose is None:
                return {'status':'localization_lost','arrived':False,'segments':segments}
            compiler=CoordinateCompiler(entry[:2]); dummy=GoalIntent('resolved',{'coordinate':entry[:2]},source='route_connection')
            navigator=Navigator(self.sim,self.grids[current_floor],self.profile,compiler,pose_provider=self.pose_provider)
            if remaining()<=0:return {'status':'route_timeout','arrived':False,'segments':segments}
            result=navigator.run(dummy,[*pose,self.grids[current_floor].z],remaining(),reset=False); segments.append(result)
            if not result['arrived']:
                # Retry a different verified portal only while still on the
                # approach floor. A failure halfway up stairs is not a licence
                # to assume the robot has reached either landing.
                if result['status'] not in {'no_known_route','blocked_start','no_progress'} or len(unavailable)>=3:
                    return {'status':result['status'],'arrived':False,'segments':segments,'route_updates':route_updates}
                unavailable.add(link_id);pose=self.estimated_pose(self.sim.observe(),current_floor)
                if pose is None:
                    return {'status':'localization_lost','arrived':False,'segments':segments}
                remaining_links,_=grounded_floor_route(self.bundle,self.profile,self.grids,current_floor,pose[:2],goal_floor,
                    goal_region.standable,unavailable)
                route_updates.append({'unavailable':sorted(unavailable),'replacement':remaining_links,'cause':result['status']})
                if remaining_links is None:return {'status':'no_verified_cross_floor_route','arrived':False,'segments':segments,'route_updates':route_updates}
                continue
            result=self.follow_connection(link,forward,remaining()); segments.append(result)
            if not result['arrived']: return {'status':result['status'],'arrived':False,'segments':segments}
            current_floor=link.to_floor if forward else link.from_floor
            completed_links.append((link_id,forward))
        pose=self.estimated_pose(self.sim.observe(),goal_floor)
        if pose is None:
            return {'status':'localization_lost','arrived':False,'segments':segments}
        final=Navigator(self.sim,self.grids[goal_floor],self.profile,self.compilers[goal_floor],
                        pose_provider=self.pose_provider,revalidation=self.revalidation,visibility=self.visibility).run(
            intent,[*pose,self.grids[goal_floor].z],remaining(),reset=False)
        segments.append(final)
        return {'status':final['status'],'arrived':final['arrived'],'segments':segments,'connections':completed_links,
                'route_updates':route_updates,'initial_route_cost_m_equivalent':total_cost,
                'connection_progress':{'completed':len(completed_links),'remaining':len(remaining_links)}}
