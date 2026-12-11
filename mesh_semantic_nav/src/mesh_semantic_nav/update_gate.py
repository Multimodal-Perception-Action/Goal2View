"""Shared update suppression; never skips sensing or safety guards.

Reachable regions depend on connected component. Goal reselection additionally
depends on the current start cell, even when free space itself is unchanged.
"""
import numpy as np
from scipy.ndimage import label


class EffectiveUpdateGate:
    def __init__(self):
        self.free=None;self.labels=None;self.context=None;self.component=None;self.planned_start=None
        self.plan_dirty=True
        self.calls=self.region_skips=self.plan_skips=0

    def decide(self, grid, start, context, overlay_changed=False, entity_ids=()):
        self.calls+=1;free=grid.free
        changed=self.free is None or not np.array_equal(free,self.free)
        if changed:self.free=free.copy();self.labels=label(free)[0]
        valid=0<=start[0]<free.shape[0] and 0<=start[1]<free.shape[1]
        component=int(self.labels[start]) if valid else 0
        reason=[]
        if changed:reason.append('effective_free_changed')
        if self.context!=context or entity_ids:reason.append('semantic_context_changed')
        if component!=self.component:reason.append('start_component_changed')
        refresh=bool(reason)
        # A retreat/wait branch may postpone planning for several observations.
        # Region refresh does not acknowledge that a new route was computed.
        if refresh:self.plan_dirty=True
        replan=self.plan_dirty or bool(overlay_changed and tuple(start)!=self.planned_start)
        if overlay_changed and not refresh:self.region_skips+=1
        if overlay_changed and not replan:self.plan_skips+=1
        self.context=context;self.component=component
        return {'refresh_region':refresh,'replan':replan,'reason':reason,
                'effective_free_changed':changed,'start_component':component}

    def planned(self,start):self.planned_start=tuple(start);self.plan_dirty=False

    def can_reuse_plan(self,start):return not self.plan_dirty and tuple(start)==self.planned_start

    def statistics(self):return {'calls':self.calls,'region_update_skips':self.region_skips,'same_start_plan_skips':self.plan_skips}
