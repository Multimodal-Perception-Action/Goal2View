"""Capability-gated full-route graph and physical elevator state machine."""
from dataclasses import dataclass
import heapq
import math
import numpy as np


def floor_route(bundle,robot,start_floor,goal_floor):
    heap=[(0.,start_floor,[])]; best={start_floor:0.}
    while heap:
        cost,floor,route=heapq.heappop(heap)
        if cost!=best[floor]: continue
        if floor==goal_floor: return route
        for link in bundle.connections:
            if not link.verified or not robot.allows(link.kind,link.requirements): continue
            if floor not in {link.from_floor,link.to_floor}: continue
            other=link.to_floor if floor==link.from_floor else link.from_floor
            value=cost+np.linalg.norm(np.asarray(link.entry)-link.exit)+(10 if link.kind=='elevator' else 0)
            if value<best.get(other,math.inf):
                best[other]=value; heapq.heappush(heap,(value,other,route+[(link.id,floor==link.from_floor)]))
    return []


@dataclass
class ElevatorState:
    phase:str='idle'
    platform_z:float=0.
    door_open:float=0.
    started:float=0.
    target_z:float=0.


class ElevatorController:
    """Actuates platform/door bodies only; never moves the robot base.

    Robot presence is a cabin sensor input. The navigation coordinator drives
    into/out of the cabin via normal velocity commands and waits during travel.
    """
    def __init__(self,physics,lower=0.,upper=.8,speed=.1,timeout=90.):
        self.physics=physics; self.lower=lower; self.upper=upper; self.speed=speed; self.timeout=timeout
        self.state=ElevatorState(platform_z=lower)

    def request(self,target_z,now):
        if self.state.phase not in {'idle','complete'}: raise RuntimeError('Elevator is busy')
        if target_z not in {self.lower,self.upper}: raise ValueError('Unknown landing')
        self.state=ElevatorState('waiting',self.state.platform_z,0.,now,target_z)

    def update(self,now,dt,cabin_occupied,doorway_clear):
        s=self.state
        if now-s.started>self.timeout and s.phase not in {'idle','complete'}: s.phase='timeout'
        if s.phase=='waiting' and now-s.started>=1.: s.phase='opening'
        elif s.phase=='opening':
            s.door_open=min(1.,s.door_open+dt)
            if s.door_open==1.: s.phase='entering'
        elif s.phase=='entering' and cabin_occupied and doorway_clear: s.phase='closing'
        elif s.phase=='closing':
            if not doorway_clear: s.phase='opening'
            else:
                s.door_open=max(0.,s.door_open-dt)
                if s.door_open==0.: s.phase='moving'
        elif s.phase=='moving':
            if not cabin_occupied: s.phase='safety_stop'
            else:
                change=np.clip(s.target_z-s.platform_z,-self.speed*dt,self.speed*dt)
                s.platform_z+=float(change)
                if abs(s.target_z-s.platform_z)<1e-6: s.phase='arrival_opening'
        elif s.phase=='arrival_opening':
            s.door_open=min(1.,s.door_open+dt)
            if s.door_open==1.: s.phase='leaving'
        elif s.phase=='leaving' and not cabin_occupied and doorway_clear: s.phase='complete'
        self.physics.set_elevator_actuators(s.platform_z,s.door_open)
        return s


def record_capability(profile,kind,trials,requirements):
    """Only independent measured successful traversals certify a capability."""
    passed=bool(trials) and all(t.get('arrived') and not t.get('fall') and not t.get('body_collision') and
                               t.get('physical_steps',0)>0 and t.get('root_pose_writes_after_reset',0)==0 for t in trials)
    from .types import digest
    keys=['arrived','status','fall','body_collision','physical_steps','root_pose_writes_after_reset','forward']
    # Full trajectories/contact logs stay in the acceptance artifact. Putting
    # megabytes of evidence in the real-time profile makes every cache key slow.
    summaries=[{k:t[k] for k in keys if k in t} for t in trials]
    profile.capabilities[kind]=dict(requirements,verified=passed,trials=summaries,evidence_digest=digest(trials))
    return passed


def grounded_floor_route(bundle,robot,grids,start_floor,start_xy,goal_floor,goal_mask,unavailable=()):
    """Portal graph includes floor paths; unreachable doors are never graph shortcuts."""
    from .planning import astar,multi_source_goals
    nodes={'start':(start_floor,grids[start_floor].cell(start_xy))}; crossing={}
    for link in bundle.connections:
        if link.id in unavailable:continue
        if not link.verified or not robot.allows(link.kind,link.requirements): continue
        if robot.name=='jetbot' and link.kind=='stairs': continue
        a,b=link.id+':entry',link.id+':exit'
        nodes[a]=(link.from_floor,grids[link.from_floor].cell(link.entry))
        nodes[b]=(link.to_floor,grids[link.to_floor].cell(link.exit))
        cost=float(np.linalg.norm(np.asarray(link.entry)-link.exit))+(1.5 if link.kind=='elevator' else 0.)
        crossing[a]=(b,cost,(link.id,True)); crossing[b]=(a,cost,(link.id,False))
    best={'start':0.}; heap=[(0.,'start',[])]; floor_cost={}
    while heap:
        cost,node,route=heapq.heappop(heap)
        if cost!=best[node]: continue
        if node=='goal': return route,cost
        floor,cell=nodes[node]; grid=grids[floor]
        edges=[]
        if floor==goal_floor:
            _,path,_=multi_source_goals(grid.free,goal_mask,cell)
            if path: edges.append(('goal',sum(math.dist(x,y)*grid.resolution for x,y in zip(path,path[1:])),None))
        if node in crossing: edges.append(crossing[node])
        for other,(f,target) in nodes.items():
            if other==node or f!=floor: continue
            key=tuple(sorted([node,other]))
            if key not in floor_cost:
                path=astar(grid.free,cell,target)
                floor_cost[key]=sum(math.dist(x,y)*grid.resolution for x,y in zip(path,path[1:])) if path else math.inf
            edges.append((other,floor_cost[key],None))
        for other,value,connection in edges:
            total=cost+value
            if total<best.get(other,math.inf):
                best[other]=total
                heapq.heappush(heap,(total,other,route+[connection] if connection else route))
    return None,math.inf
