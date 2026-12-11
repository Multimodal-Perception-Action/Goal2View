"""Plan and follow complete 3D NavMesh routes without access to evaluator viewpoints."""
import math
import numpy as np
import habitat_sim
from dual_map.hssd_policy import DualMapPolicy, wrap

class Navigator:
    pose=DualMapPolicy.pose
    try_step=DualMapPolicy.try_step
    def __init__(self,sim,surface,category):
        self.sim,self.pf,self.surface=sim,sim.pathfinder,surface
        self.pts,self.owners,self.islands,self.cells=surface.goals(category)
        self.step,self.turn=surface.step,surface.turn
        self.rejected=set()
        self.history={}
        self.trace=[]
        self.stop_reason=None
        self.route=None
        self.goal=None
        self.last_forward=None
        self.stalls=0

    def stop(self,why):
        self.stop_reason=why
        return "STOP"

    def cell(self,pos):
        return tuple(np.floor((pos[[0,2]]-self.surface.origin)/self.surface.res).astype(int))

    def reject(self,ids):
        # Original continuous-pose veto masks the surrounding 3x3 horizontal cells.
        for i in ids:
            x,z=self.cell(self.pts[i])
            for dx in (-1,0,1):
                for dz in (-1,0,1):
                    for j in self.cells.get((x+dx,z+dz),()):
                        if abs(self.pts[j,1]-self.pts[i,1])<.12:self.rejected.add(j)
        self.route=None

    def plan(self,pos):
        ids=np.flatnonzero(self.islands==self.pf.get_island(pos.astype("f4")))
        if self.rejected:ids=ids[~np.isin(ids,list(self.rejected))]
        if not len(ids):
            self.stop_reason="no_visible_goals" if not len(self.pts) else "no_remaining_goals_on_start_island"
            return False
        # The Euclidean distance is a lower bound on any surface route.
        # Batching ordered ends avoids expensive searches to dominated candidates.
        distances=np.linalg.norm(self.pts[ids]-pos,axis=1)
        order=np.argsort(distances,kind="stable")
        ids,distances=ids[order],distances[order]
        best=math.inf;goal=None
        for k in range(0,len(ids),64):
            if distances[k]>best+1.e-5:break
            choices=ids[k:k+64]
            path=habitat_sim.MultiGoalShortestPath()
            path.requested_start=pos.astype("f4");path.requested_ends=self.pts[choices]
            if self.pf.find_path(path) and path.geodesic_distance<best:
                best=float(path.geodesic_distance)
                goal=int(choices[path.closest_end_point_index])
                route=np.asarray(path.points,dtype=float)
        if goal is None:
            self.stop_reason="no_3d_route"
            return False
        dense=[route[0]]
        for a,b in zip(route,route[1:]):
            n=max(1,math.ceil(np.linalg.norm(b-a)/self.surface.res))
            dense.extend(np.linspace(a,b,n+1)[1:])
        self.route=np.array(dense);self.route_i=0;self.goal=goal
        self.trace.append(dict(endpoint=self.pts[goal].tolist(),object_id=int(self.owners[goal]),
                               geodesic_m=best,candidates_on_island=len(ids)))
        return True

    def act(self):
        pos,yaw=self.pose()
        here=self.cell(pos)
        near=[i for i in self.cells.get(here,()) if i not in self.rejected and abs(self.pts[i,1]-pos[1])<=.12]
        if near:
            i=min(near,key=lambda j:abs(self.pts[j,1]-pos[1]))
            eye,hfov,vfov=self.surface.camera
            sensor=pos.copy();sensor[1]+=eye
            score,desired=self.surface.rays.measure(sensor,int(self.owners[i]),yaw,hfov,vfov)
            if self.accept_stop(score[0]):return self.stop("confirmed_visible_region")
            delta=wrap(desired[0]-yaw)
            if abs(delta)>self.turn/2+1e-6:return "TURN_RIGHT" if delta>0 else "TURN_LEFT"
            self.reject([i])
        if self.last_forward is not None and np.linalg.norm(pos-self.last_forward)<self.step*.25:
            self.stalls+=1;self.route=None
        self.last_forward=None
        if self.route is None and not self.plan(pos):return self.stop(self.stop_reason)
        # Match within a forward window to avoid jumping to overlapping floors/corridors.
        tail=self.route[self.route_i:self.route_i+32]
        self.route_i+=int(np.argmin(np.linalg.norm(tail-pos,axis=1)))
        i=self.route_i
        while i+1<len(self.route) and np.linalg.norm(self.route[i]-pos)<1.55*self.step:i+=1
        target=self.route[i]
        delta=target-pos
        angle=math.atan2(delta[2],delta[0])
        key=(here,round(pos[1]/.1),round(yaw/self.turn))
        self.history[key]=self.history.get(key,0)+1
        if self.history[key]>5 and self.goal is not None:
            self.reject([self.goal])
            if self.history[key]>12:return self.stop("no_progress")
        options=[]
        turns=round(2*math.pi/self.turn)
        for k in range(-(turns//2),turns-turns//2):
            th=yaw+k*self.turn; nxt=pos.copy()
            nxt[[0,2]]+=self.step*np.array([math.cos(th),math.sin(th)])
            actual=self.try_step(pos,nxt)
            if not np.isfinite(actual).all() or np.linalg.norm(actual[[0,2]]-nxt[[0,2]])>.04:continue
            dest=(self.cell(actual),round(actual[1]/.1),round(wrap(th)/self.turn))
            penalty=.045*max(0,self.history.get(dest,0)-1)
            cost=np.linalg.norm(target-actual)+.012*abs(k)+penalty
            options.append((cost,abs(wrap(th-angle)),k))
        if not options:return self.stop("no_valid_forward_motion")
        k=min(options)[2]
        if k:return "TURN_RIGHT" if k>0 else "TURN_LEFT"
        self.last_forward=pos.copy()
        return "MOVE_FORWARD"
