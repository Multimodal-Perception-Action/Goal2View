from mesh_semantic_nav.evaluation import score_physical_endpoint
import pytest


def test_estimated_arrival_is_not_physical_success():
    score=score_physical_endpoint({'arrived':True,'status':'arrived'},[{'xyz':[0.,0.,.1]}],[1.,0.])
    assert score['controller_arrived'] and not score['physical_success']
    score=score_physical_endpoint({'arrived':True,'status':'arrived'},[{'xyz':[1.,0.,.1]}],[1.,0.])
    assert score['physical_success']


def test_semantic_gt_must_be_independent():
    trajectory=[{'xyz':[0.,0.,.1]}]
    score=score_physical_endpoint({'arrived':True},trajectory)
    assert score['semantic_success'] is None and score['physical_success'] is None
    with pytest.raises(ValueError):
        score_physical_endpoint({'arrived':True},trajectory,annotation={'provenance':'prediction'})


def test_unsafe_endpoint_is_never_success():
    for status in ['wheel_foot_obstacle','body_collision','fall']:
        assert not score_physical_endpoint({'status':status},[{'xyz':[0,0,.1]}],[0,0])['physical_success']


def test_coordinate_goal_checks_continuous_distance():
    from mesh_semantic_nav.regions import CoordinateCompiler
    goal=CoordinateCompiler([0.,0.],.12)
    assert goal.contains_pose([.119,0,0])
    assert not goal.contains_pose([.121,0,0])


def test_semantic_grid_hit_is_not_continuous_goal_hit():
    from mesh_semantic_nav.fixtures import room,fixture_profile
    from mesh_semantic_nav.geometry import build_grid
    from mesh_semantic_nav.regions import RegionCompiler
    from mesh_semantic_nav.types import GoalIntent
    b=room();p=fixture_profile();g=build_grid(b,'0',p,.05);compiler=RegionCompiler(b,p,True)
    r=compiler.compile(GoalIntent('resolved',{'op':'near','anchors':['table'],'distance':.75}),g,g.cell((-2,-2)))
    outside=[-1.245536,-1.098918,0]
    assert r.semantic[g.cell(outside)]  # independently observed regression
    count=len(compiler.cache)
    assert not compiler.contains_pose(outside)
    assert compiler.contains_pose([-1.22,-1.07,0])
    assert len(compiler.cache)==count  # continuous checks do not grow cache per pose
