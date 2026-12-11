"""Randomized regression for deferred replanning, independent of scene1 traces."""
import hashlib
import numpy as np
from scipy.ndimage import label
from mesh_semantic_nav.types import Grid,GoalRegion
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.update_gate import EffectiveUpdateGate


def test_deferred_replans_match_full_replanning_across_map_goal_and_pose_changes():
    rng=np.random.default_rng(1846)
    grid=Grid((0.,0.),1.,np.ones((9,11),bool),np.zeros((9,11),bool))
    goals=np.zeros((9,11),bool);goals[7,8]=goals[7,9]=True
    gate=EffectiveUpdateGate();reference=RegionPlanner();optimized=RegionPlanner()
    held=route=None;start=(1,1);full_calls=opt_calls=0
    for step in range(160):
        changed=False
        if step%5==1:
            cell=tuple(rng.integers([0,0],grid.free.shape));grid.dynamic_blocked[cell]^=True;changed=True
        if step%13==2:
            start=tuple(np.argwhere(grid.free)[rng.integers(grid.free.sum())])
        if step%19==3:
            goals[:]=False;goals[tuple(rng.integers([0,0],grid.free.shape))]=True
        context=hashlib.sha256(goals.tobytes()).hexdigest()
        decision=gate.decide(grid,start,context,changed)
        components=label(grid.free)[0];component=components[start]
        standable=goals & grid.free;reachable=standable & (components==component) if component else np.zeros_like(goals)
        current=GoalRegion(goals.copy(),standable,reachable,'0',context,set(),'valid' if reachable.any() else 'no_known_route')
        if held is None or decision['refresh_region']:held=current
        for field in ['semantic','standable','reachable']:assert np.array_equal(getattr(current,field),getattr(held,field))
        if step%4 in (1,2):continue  # controller temporarily postpones planning
        expected=reference.plan(grid,current,start);full_calls+=1
        if route is None or not route.cells or decision['replan'] or not gate.can_reuse_plan(start):
            route=optimized.plan(grid,held,start);gate.planned(start);opt_calls+=1
        assert route.goal==expected.goal and route.cells==expected.cells
    assert opt_calls<full_calls
