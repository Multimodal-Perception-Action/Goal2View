"""Geometry-only, budgeted replacement of weak approach views in the original atlas."""
import numpy as np
from context147 import Navigator

def masks(surface,category,pts,owners,islands):
    cache=surface.__dict__.setdefault('view_support',{})
    if category in cache:return cache[category]
    weak=np.zeros(len(pts),bool); preferred=np.ones(len(pts),bool)
    for oid in np.unique(owners):
        samples=surface.rays.samples.get(int(oid))
        if samples is None or len(samples)<4:continue
        cloud=samples[:,[0,2]]
        center=np.median(cloud,axis=0)
        axes=np.linalg.eigh(np.cov(cloud.T))[1]
        width=np.ptp(cloud@axes[:,1]); thickness=np.ptp(cloud@axes[:,0])
        height=np.ptp(samples[:,1])
        entity=np.flatnonzero(owners==oid)
        for level in np.unique(islands[entity]):
            ids=entity[islands[entity]==level]
            delta=pts[ids][:,[0,2]]-center;dist=np.linalg.norm(delta,axis=1)
            if width>.20 and height>.22 and thickness<max(.14,.18*width):
                facing=np.abs(delta@axes[:,0])/np.maximum(.001,dist)
                weak[ids]=facing<.45
                preferred[ids]=facing>=.65
            elif width>=1.5:
                closest=float(dist.min())
                weak[ids]=dist>max(1.65,closest+.55)
                preferred[ids]=dist<=max(1.45,closest+.35)
    cache[category]=(weak,preferred)
    return weak,preferred

class RevisedNavigator(Navigator):
    def __init__(self,sim,surface,category):
        super().__init__(sim,surface,category)
        self.changes=[]
        self.category=category
        self.first=True
    def plan(self,pos):
        found=super().plan(pos)
        if not self.first or not found:return found
        self.first=False
        weak,preferred=masks(self.surface,self.category,self.pts,self.owners,self.islands)
        if not weak[self.goal]:return True
        original=self.trace[-1];route0,goal0=self.route,self.goal
        # Keep a continuous-pose view rejection in effect if planning follows a turn.
        old_rejected=self.rejected.copy()
        self.rejected.update(np.flatnonzero(~preferred))
        cap=min(.60,.20+.05*original['geodesic_m'])
        if super().plan(pos):
            new=self.trace[-1]
            if new['geodesic_m']<=original['geodesic_m']+cap+1.e-5:
                self.changes.append(dict(from_plan=original,to_plan=new,cap=cap))
                self.trace[-2:]=[new]
                return True
            self.trace.pop()
        self.route,self.goal,self.rejected=route0,goal0,old_rejected
        self.stop_reason=None;self.route_i=0
        return True
