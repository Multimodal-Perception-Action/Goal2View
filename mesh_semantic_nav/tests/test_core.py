import json
import numpy as np
import pytest
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.fixtures import room, fixture_profile, MeshBuilder
from mesh_semantic_nav.geometry import build_grid, projected_union
from mesh_semantic_nav.types import GoalIntent, Grid, Floor
from mesh_semantic_nav.planning import astar, DStarLite, RegionPlanner
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.language import RuleParser, BudgetLedger, BudgetExhausted
from mesh_semantic_nav.compression import compress, decode


def test_roundtrip_and_corruption(tmp_path):
    b=room(); path=tmp_path/'map'; b.save(path)
    copy=MapBundle.load(path)
    assert copy.fingerprint==b.fingerprint
    assert np.array_equal(copy.face_entities,b.face_entities)
    m=json.loads((path/'manifest.json').read_text(encoding='utf-8')); m['entities'][0]['label']='tampered'
    (path/'manifest.json').write_text(json.dumps(m),encoding='utf-8')
    with pytest.raises(ValueError): MapBundle.load(path)


def test_projection_glass_hole_overhang():
    b=room(); g=build_grid(b,'0',fixture_profile(),.1)
    assert not g.free[g.cell((0,0))]
    assert not g.free[g.cell((-3.9,0))]
    assert g.free[g.cell((2,-1))]  # elevated object is above the robot
    triangle=np.array([[[0,0,0],[0,1,0],[0,1,2]]])
    assert projected_union(triangle,.2,.8).length > 0  # vertical glass retained
    mb=MeshBuilder(); mb.box('left',[-1,0,-.05],[1,4,.1]); mb.box('right',[1,0,-.05],[1,4,.1])
    holed=build_grid(mb.bundle([Floor('0',0,['left','right'])]),'0',fixture_profile(),.1)
    assert not holed.free[holed.cell((0,0))]


def test_dstar_changes_match_astar():
    rng=np.random.default_rng(21); free=rng.random((20,25))>.15
    start,goal=(1,1),(18,23); free[start]=free[goal]=True
    solver=DStarLite(free,start,goal)
    for _ in range(12):
        path=solver.solve(); reference=astar(free,start,goal)
        assert bool(path)==bool(reference)
        def length(p): return sum(np.linalg.norm(np.subtract(a,b)) for a,b in zip(p,p[1:]))
        assert length(path)==pytest.approx(length(reference),abs=1e-5)
        for p,q in zip(path,path[1:]):
            if p[0]!=q[0] and p[1]!=q[1]: assert free[p[0],q[1]] and free[q[0],p[1]]
        r,c=rng.integers([0,0],free.shape); free[r,c]=~free[r,c]
        free[start]=free[goal]=True; solver.update(free,start)
    blocked=np.array([[True,False],[False,True]])
    assert astar(blocked,(0,0),(1,1))==[]


def test_goal_set_reselection_index_equivalence():
    b=room(); robot=fixture_profile(); g=build_grid(b,'0',robot,.1); start=g.cell((-2,-2))
    a=RegionCompiler(b,robot); c=RegionCompiler(b,robot,indexed=True); planner=RegionPlanner()
    for expression in [{'op':'near','anchors':['table']}, {'op':'between','anchors':['chair','table']},
                       {'op':'left','anchors':['table'],'frame':'object'}, {'op':'end_near','anchors':['table','chair']}]:
        intent=GoalIntent('resolved',expression)
        x,y=a.compile(intent,g,start),c.compile(intent,g,start)
        assert np.array_equal(x.semantic,y.semantic)
        assert np.array_equal(x.reachable,y.reachable)
        c.compile(intent,g,start)
    assert c.hits>=4
    intent=GoalIntent('resolved',{'op':'near','anchors':['table']})
    r=c.compile(intent,g,start); first=planner.plan(g,r,start)
    assert first.cells
    g.dynamic_blocked[first.goal]=True; g.version+=1
    second=planner.plan(g,c.compile(intent,g,start),start)
    assert second.cells and second.goal!=first.goal and second.reinitialized
    b.entity('table').yaw=np.pi/2; b.entity('table').version+=1; c.invalidate(['table'])
    expr=GoalIntent('resolved',{'op':'front','anchors':['table'],'frame':'object'})
    assert np.array_equal(a.compile(expr,g,start).semantic,c.compile(expr,g,start).semantic)


def test_unknown_and_ambiguous():
    b=room(); parser=RuleParser()
    assert parser.parse('去火箭附近',b).status=='entity_not_found'
    assert parser.parse('柜子前面',b,{'frame':'object'}).status=='needs_clarification'
    b.entity('chair').aliases.append('桌子')
    assert parser.parse('桌子附近',b).status=='needs_clarification'


def test_ground_near_region_excludes_anchor_footprint():
    # Analytic fixture assertion, independent of GeometryStore/region output.
    b=room();robot=fixture_profile();g=build_grid(b,'0',robot,.05)
    r=RegionCompiler(b,robot).compile(GoalIntent('resolved',{'op':'near','anchors':['table']}),g,g.cell((-2,-2)))
    assert not r.semantic[g.cell((0,0))]
    assert r.semantic[g.cell((0,-1.1))]


def test_unrelated_entity_revision_preserves_cached_primitive():
    b=room();robot=fixture_profile();grid=build_grid(b,'0',robot,.1)
    compiler=RegionCompiler(b,robot,True);start=grid.cell((-2,-2))
    intent=GoalIntent('resolved',{'op':'near','anchors':['table']})
    before=compiler.compile(intent,grid,start);misses=compiler.misses
    transform=np.eye(4);transform[0,3]=.1
    b.revise_entity('chair',transform);compiler.invalidate(['chair'])
    # Geometry changed, so rebuild the current traversability grid globally.
    new_grid=build_grid(b,'0',robot,.1);after=compiler.compile(intent,new_grid,start)
    assert compiler.misses==misses and compiler.hits>=1
    assert np.array_equal(before.semantic,after.semantic)
    exact=RegionCompiler(b,robot).compile(intent,new_grid,start)
    assert np.array_equal(after.reachable,exact.reachable)


@pytest.mark.parametrize('relation,inside,outside',[
    ('front',[1.2,0],[-1.2,0]),('behind',[-1.2,0],[1.2,0]),
    ('left',[0,.7],[0,-.7]),('right',[0,-.7],[0,.7])])
def test_direction_protocol_against_independent_fixture_points(relation,inside,outside):
    b=room();p=fixture_profile();g=build_grid(b,'0',p,.05)
    compiler=RegionCompiler(b,p,True)
    compiler.compile(GoalIntent('resolved',{'op':relation,'anchors':['table'],'frame':'world'}),g,g.cell((-2,-2)))
    assert compiler.contains_pose(inside) and not compiler.contains_pose(outside)


def test_conjunction_requires_both_spatial_conditions():
    b=room();p=fixture_profile();g=build_grid(b,'0',p,.05)
    compiler=RegionCompiler(b,p,True)
    expression={'op':'and','children':[{'op':op,'anchors':['table'],'frame':'world'} for op in ['front','left']]}
    compiler.compile(GoalIntent('resolved',expression),g,g.cell((-2,-2)))
    assert compiler.contains_pose([1.2,.7]) and not compiler.contains_pose([1.2,-.7])


def test_budget_fail_closed(tmp_path):
    ledger=BudgetLedger(tmp_path/'charges.db',.1)
    a=ledger.reserve(.08)
    with pytest.raises(BudgetExhausted): ledger.reserve(.03)
    ledger.settle(a,.02)
    b=ledger.reserve(.07); ledger.settle(b,None)
    assert ledger.summary()['committed_usd']==pytest.approx(.09)


def test_compression_actual_bytes_and_no_false_free():
    rng=np.random.default_rng(4); free=rng.random((80,80))>.2
    g=Grid((0,0),.05,np.ones_like(free),~free)
    for ratio in [1.,.5,.25,.125]:
        for strategy in ['geometry','route','route_detour']:
            data, stats=compress(g,{'catalog':{'a':'table'}},ratio,strategy,[(1,c) for c in range(80)])
            if data is None: assert stats['status']=='infeasible_metadata_budget'
            else:
                assert len(data)<=stats['budget']
                _,decoded=decode(data); assert not (decoded & ~free).any()
                if ratio==1: assert np.array_equal(free,decoded)


def test_provider_upper_cost_violation_is_durable(tmp_path):
    ledger=BudgetLedger(tmp_path/'charges.db',5.)
    token=ledger.reserve(.01)
    with pytest.raises(RuntimeError): ledger.settle(token,.02)
    ledger.settle(token,None)
    assert ledger.summary()['committed_usd']==pytest.approx(.02)
    with pytest.raises(BudgetExhausted): ledger.reserve(.01)


def test_building_budget_includes_all_floors():
    from mesh_semantic_nav.compression import compress_building,decode_building
    rng=np.random.default_rng(12); grids={}
    for f in ['0','1']:
        free=rng.random((32,32))>.2
        grids[f]=Grid((0,0),.1,np.ones_like(free),~free,f,float(f)*3)
    for ratio in [1.,.5,.25,.125]:
        data,stats=compress_building(grids,{'catalog':{},'robot':'fixture'},ratio,'route_detour')
        if data is None: assert stats['status']=='infeasible_metadata_budget'
        else:
            assert len(data)<=stats['budget']
            _,out=decode_building(data)
            for floor,g in grids.items():
                assert not (out[floor].free & ~g.free).any()
                if ratio==1: assert np.array_equal(out[floor].free,g.free)
