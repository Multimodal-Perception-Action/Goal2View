"""Static HSSD control: independent semantic regions, on-demand walkability checks."""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from dual_map.hssd_policy import DualMapPolicy, NEAR_METRES


class OnDemandGoals:
    def __init__(self, semantic, walkable):
        self.semantic = semantic
        self.walkable = walkable

    def __getitem__(self, cell):
        # The controller tests the live robot cell before issuing STOP.
        return self.semantic[cell] and self.walkable[cell]

    def __and__(self, current_walkable):
        # Called by the unchanged multi_source_goals. Its mask includes locally banned cells.
        return self.semantic & current_walkable


class NoEndpointOwner:
    def __getitem__(self, cell):
        # The inherited planner writes an integer solely to its diagnostic trace.
        return -1


class UnlinkedPolicy(DualMapPolicy):
    def snapshot(self, pos):
        self.height = float(pos[1])
        self.free = np.asarray(self.pf.get_topdown_view(self.res, self.height), dtype=bool)
        self.banned = np.zeros_like(self.free)
        semantic = np.zeros_like(self.free)
        for item, mask in self.entities:
            if item["max_y"] < self.height-.3 or item["min_y"] > self.height+2.1:
                continue
            margin = int(math.ceil(NEAR_METRES/self.sem_res))+2
            distance = distance_transform_edt(~np.pad(mask, margin))*self.sem_res
            near = (distance > 0) & (distance <= NEAR_METRES)
            origin = (np.array(item["origin_xz"])-margin)*self.sem_res
            lo = np.maximum(np.asarray(self.rc(origin))-1, 0)
            hi = np.minimum(np.asarray(self.rc(origin+np.array(near.shape[::-1])*self.sem_res))+2, semantic.shape)
            if np.any(hi <= lo):
                continue
            r,c = np.mgrid[lo[0]:hi[0],lo[1]:hi[1]]
            uv = np.rint((self.cells(np.stack([r,c],axis=-1))-origin)/self.sem_res).astype(int)
            u,v = uv[...,0],uv[...,1]
            ok = (u>=0)&(v>=0)&(u<near.shape[1])&(v<near.shape[0])
            rr,cc = r[ok],c[ok]
            semantic[rr,cc] |= near[v[ok],u[ok]]
        self.target = OnDemandGoals(semantic, self.free)
        self.owner = NoEndpointOwner()
