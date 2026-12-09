import copy,math
import numpy as np
import pytest
from shapely.geometry import Point,mapping
from mesh_semantic_nav.fixtures import room,fixture_profile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.types import GoalIntent,Grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.query_cache import ComparisonCompiler,BoundedQueryCache
from mesh_semantic_nav.update_gate import EffectiveUpdateGate
from mesh_semantic_nav.scoring_geometry import AnalyticAnnotationScorer


def test_analytic_circle_not_polygon_approximation_and_no_tolerance():
    b=room();s=AnalyticAnnotationScorer(b)
    # Independent simple reference geometry isolates arc discretization.
    s.raw['table']=Point(0,0)
    expr={'op':'near','anchors':['table'],'distance':.75}
    theta=math.pi/256
    inside=Point((.75-1e-6)*math.cos(theta),(.75-1e-6)*math.sin(theta))
    outside=Point((.75+1e-6)*math.cos(theta),(.75+1e-6)*math.sin(theta))
    assert not s.raw['table'].buffer(.75,quad_segs=64).covers(inside)
    assert s.relation_contains(expr,inside)
    assert not s.relation_contains(expr,outside)
    assert not s.relation_contains(expr,Point(0,0))


def test_gate_reuses_region_but_not_start_dependent_goal_selection():
    g=Grid((0.,0.),1.,np.ones((5,5),bool),np.zeros((5,5),bool))
    gate=EffectiveUpdateGate();assert gate.decide(g,(1,1),'a')['refresh_region'];gate.planned((1,1))
    same=gate.decide(g,(1,1),'a',True)
    assert not same['refresh_region'] and not same['replan']
    moved=gate.decide(g,(1,2),'a',True)
    assert not moved['refresh_region'] and moved['replan']
    assert gate.decide(g,(1,2),'b')['refresh_region']
    g.dynamic_blocked[2,:]=True
    assert gate.decide(g,(1,1),'b')['refresh_region']
    assert gate.decide(g,(3,1),'b')['refresh_region']


def test_deferred_plan_stays_dirty_until_acknowledged_and_start_is_checked():
    g=Grid((0.,0.),1.,np.ones((6,6),bool),np.zeros((6,6),bool));gate=EffectiveUpdateGate()
    gate.decide(g,(1,1),'a');gate.planned((1,1))
    g.dynamic_blocked[4,4]=True
    assert gate.decide(g,(1,1),'a',True)['replan']
    # Simulate retreat skipping planner, then no new overlay on the next frame.
    assert gate.decide(g,(1,2),'a',False)['replan']
    assert not gate.can_reuse_plan((1,2))
    gate.planned((1,2))
    assert not gate.decide(g,(1,2),'a',False)['replan']
    assert gate.can_reuse_plan((1,2)) and not gate.can_reuse_plan((1,3))


@pytest.mark.parametrize('strategy',['whole','memo','dependency'])
def test_bounded_methods_match_exact_after_related_unrelated_and_robot_changes(strategy):
    b=room();robot=fixture_profile();g=build_grid(b,'0',robot,.1);start=g.cell((-2,-2))
    c=ComparisonCompiler(b,robot,strategy,40000)
    child={'op':'near','anchors':['table']}
    intents=[GoalIntent('resolved',child),GoalIntent('resolved',{'op':'and','children':[child,{'op':'near','anchors':['chair'],'distance':2.}]})]
    for revision in range(3):
        if revision:
            transform=np.eye(4);transform[0,3]=.25
            b.revise_entity('chair',transform=transform);c.invalidate(['chair'])
        reference=RegionCompiler(b,robot)
        for intent in intents*2:
            got=c.compile(intent,g,start);expected=reference.compile(intent,g,start)
            for key in ['semantic','standable','reachable']:assert np.array_equal(getattr(got,key),getattr(expected,key))
            assert c.store.bytes()<=40000
        g.dynamic_blocked[0,:]=True
    robot.margin+=.01
    assert np.array_equal(c.compile(intents[0],g,start).semantic,RegionCompiler(b,robot).compile(intents[0],g,start).semantic)


def test_reverse_index_and_scanning_have_same_selective_invalidation():
    stores=[BoundedQueryCache(20000,reverse_index=x) for x in [False,True]]
    for s in stores:
        s.put('a',np.zeros((20,20),bool),['one']);s.put('b',np.ones((20,20),bool),['two'])
        assert s.invalidate(['one'])==1
        assert s.get('a') is None and s.get('b').all()
    assert stores[0].entries_examined==2 and stores[1].entries_examined==1
    assert stores[1].reverse=={'two':{'b'}}


def test_small_budget_evicts_metadata_and_geometry_without_hidden_cache():
    s=BoundedQueryCache(1500,True)
    for i in range(10):
        s.put(str(i),np.ones((20,20),bool),[str(i)])
        assert s.bytes()<=1500
    assert s.evictions>0 and set(s.reverse)==set(s.entries)
    with pytest.raises(ValueError):BoundedQueryCache(1)
