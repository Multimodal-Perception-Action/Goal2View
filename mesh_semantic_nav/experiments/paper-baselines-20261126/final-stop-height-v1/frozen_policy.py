"""Known-mesh ObjectNav policy; no reference poses, rewards or episode IDs."""
from collections import deque
import math
import numpy as np
import habitat_sim
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from frozen_nav import Navigator
from dual_map.hssd_policy import wrap
from observability import catalog

class SupportedNavigator(Navigator):
    def __init__(self, sim, surface, category, use_views=True):
        super().__init__(sim,surface,category)
        self.category=category
        self.use_views=use_views
        self.initial_plan=True
        self.chasing=False
        self.follower=None
        self.recent=deque(maxlen=48)
        self.steps=0
        self.attempts=0
        self.events=[]
        self.failed_stands=[]

    def plan(self,pos):
        ok=super().plan(pos)
        if not ok or not self.initial_plan:return ok
        self.initial_plan=False
        if not self.use_views:return True
        quality=catalog(self.surface,self.category,self.pts,self.owners,self.surface.goals(self.category)[2])
        island=self.islands[self.goal]
        here=self.islands==island
        old_quality=float(quality[self.goal])
        # The lower score of a few outliers cannot independently disqualify an instance.
        keys=np.unique(self.owners[here]);support={}
        for oid in keys:
            vals=quality[here & (self.owners==oid)]
            support[int(oid)]=float(np.percentile(vals,85))
        best=max(support.values())
        if old_quality>=.12 or old_quality>=.5*best:return True
        good=np.zeros(len(quality),bool)
        for oid,score in support.items():
            if score>=min(.12,.50*best):
                good|=here & (self.owners==oid) & (quality>=max(min(.16,.67*best),1.75*old_quality,.45*score))
        if not good.any():return True
        old=self.trace[-1];route0,goal0=self.route,self.goal
        prev=self.rejected
        self.rejected=prev.union(np.flatnonzero(~good))
        try:found=super().plan(pos)
        finally:self.rejected=prev
        cap=min(4.,1.+.32*old['geodesic_m'])
        if support[int(self.owners[goal0])]<min(.075,.35*best):
            cap=min(8.,2.+.50*old['geodesic_m'])
        if found:
            new=self.trace[-1]
            if new['geodesic_m']<=old['geodesic_m']+cap and self.goal!=goal0:
                self.chasing=True
                self.recent.clear()
                self.events.append(dict(kind='view_switch',old_id=old['object_id'],new_id=new['object_id'],
                    old_q=old_quality,new_q=float(quality[self.goal]),extra_m=new['geodesic_m']-old['geodesic_m']))
                return True
            self.trace.pop()
        self.route,self.goal,self.route_i=route0,goal0,0
        self.stop_reason=None
        return True

    def alternative(self,pos):
        # Exclude only previously attempted stations when searching. Keep the
        # accepted full map for future episodes and do not erase any scene evidence.
        if self.goal is not None:self.failed_stands.append(self.pts[self.goal].copy())
        if self.attempts>=3:return False
        self.attempts+=1
        prev=self.rejected
        self.rejected=set()
        for point in self.failed_stands:
            self.rejected.update(np.flatnonzero(np.linalg.norm(self.pts-point,axis=1)<.42))
        try:found=super().plan(pos)
        finally:self.rejected=prev
        self.follower=None
        self.recent.clear()
        self.stop_reason=None
        if found:self.events.append(dict(kind='replace_stand',attempt=self.attempts,oid=int(self.owners[self.goal])))
        return found

    def follow(self,pos,yaw):
        while self.goal is not None:
            target=self.pts[self.goal]
            gap=np.linalg.norm(target-pos)
            if self.follower is None:
                self.follower=ShortestPathFollower(self.sim,.085,return_one_hot=False,stop_on_error=False)
            try:act=int(self.follower.get_next_action(target) or 0)
            except habitat_sim.errors.GreedyFollowerError:
                act=0
            if act in (1,2,3):return ('STOP','MOVE_FORWARD','TURN_LEFT','TURN_RIGHT')[act]
            if gap<=.25 and abs(target[1]-pos[1])<=.13:
                eye,hfov,vfov=self.surface.camera
                sensor=pos.copy();sensor[1]+=eye
                score,desired=self.surface.rays.measure(sensor,int(self.owners[self.goal]),yaw,hfov,vfov)
                turn=wrap(desired[0]-yaw)
                if abs(turn)>self.turn/2+1.e-6:return 'TURN_RIGHT' if turn>0 else 'TURN_LEFT'
                if self.accept_stop(score[0]):return self.stop('confirmed_visible_after_approach')
            if not self.alternative(pos):break
        self.chasing=False;self.route=None
        # Resume the original controller if the bounded fallback is exhausted.
        return super().act()

    def act(self):
        pos,yaw=self.pose()
        self.steps+=1;self.recent.append(pos.copy())
        if self.chasing:
            if len(self.recent)==self.recent.maxlen:
                trail=np.asarray(self.recent)
                if np.linalg.norm(trail-trail[-1],axis=1).max()<.45:
                    if not self.alternative(pos):
                        self.chasing=False;self.route=None
                        return super().act()
            return self.follow(pos,yaw)
        action=super().act()
        if self.chasing:
            # Planning has just selected a stand; use a single consistent follower.
            self.last_forward=None
            return self.follow(pos,yaw)
        if action=='STOP' and self.stop_reason=='confirmed_visible_region':return action
        stalled=False
        if len(self.recent)==self.recent.maxlen:
            trail=np.array(self.recent)
            stalled=np.linalg.norm(trail[-1]-trail[0])<.45 and np.linalg.norm(trail-trail[-1],axis=1).max()<1.0
        if self.attempts==0 and (stalled or action=='STOP') and self.goal is not None:
            self.events.append(dict(kind='recover',step=self.steps,reason=self.stop_reason or 'stalled'))
            self.chasing=True;self.stop_reason=None;self.recent.clear()
            return self.follow(pos,yaw)
        return action
