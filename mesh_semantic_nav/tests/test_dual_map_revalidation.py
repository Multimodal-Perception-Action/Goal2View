from pathlib import Path
import runpy

import numpy as np
import pytest

from mesh_semantic_nav.fixtures import MeshBuilder, fixture_profile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.revalidation import Check, Finding, Revalidation, RouteProgress
from mesh_semantic_nav.semantic_sensors import Landmark, MarkerObserver, RGBDFrame, SemanticPoseProvider
from mesh_semantic_nav.software_camera import render
from mesh_semantic_nav.types import Floor, RoutePlan
from mesh_semantic_nav.viewpoints import MeshVisibility


def sample_scene():
    b=MeshBuilder()
    b.box('floor',[0,0,-.05],[5,4,.1])
    b.box('chair',[1,0,.25],[.3,.3,.5],properties={'movable':True})
    b.box('wall',[0,0,.5],[.12,1.,1.])
    bundle=b.bundle([Floor('0',0,['floor'])])
    profile=fixture_profile()
    return bundle,build_grid(bundle,'0',profile,track_movable=True),profile


def test_movement_requires_independent_confirmation_and_rollback():
    bundle,grid,profile=sample_scene()
    compiler=RegionCompiler(bundle,profile,True)
    check=Check('chair','0',(-.3,.9),0.,entity='chair')
    review=Revalidation([check],lambda *_:None)
    before=bundle.entity('chair').version
    def finding(id,t,yaw,verified=True):
        return Finding('chair',id,t,(-.3,.9,yaw),'moved',1.,(1.6,.5),'0',verified)
    assert review.confirm(check,finding('bad',1.,0.,False),compiler,grid,1.)==('unknown',[])
    assert review.confirm(check,finding('f1',2.,0.),compiler,grid,2.)==('unknown',[])
    assert review.confirm(check,finding('f1',2.1,.2),compiler,grid,2.1)==('unknown',[])
    assert review.confirm(check,finding('f2',2.2,.01),compiler,grid,2.2)==('unknown',[])
    assert review.confirm(check,finding('f3',2.3,.2),compiler,grid,2.3)==('moved',['chair'])
    assert bundle.entity('chair').version==before+1
    assert np.allclose(review.center(bundle,'chair'),(1.6,.5))
    wall=grid.static_blocked.copy()
    review.rollback(review.revisions[-1],compiler,grid)
    assert np.allclose(review.center(bundle,'chair'),(1.,0.)) and np.array_equal(wall,grid.static_blocked)


def test_projected_coverage_does_not_treat_occluder_or_no_depth_as_absence():
    h=w=60
    K=np.array([[50.,0.,30.],[0.,50.,30.],[0.,0.,1.]])
    pose=np.eye(4);pose[2,3]=1.
    def frame(d):
        return RGBDFrame('1',0,np.zeros((h,w,3),np.uint8),np.full((h,w),d),K,np.eye(4))
    assert MarkerObserver.clear_coverage(frame(.5),pose,.2)==0.
    assert MarkerObserver.clear_coverage(frame(np.inf),pose,.2)==0.
    assert MarkerObserver.clear_coverage(frame(1.2),pose,.2)==1.


def test_rgbd_renderer_depth_occlusion_and_visible_stance():
    xyz=np.array([[[-.3,-.3,1.],[.3,-.3,1.],[0.,.3,1.]],
                  [[-.6,-.6,2.],[.6,-.6,2.],[0.,.6,2.]]])
    K=np.array([[40.,0.,25.],[0.,40.,25.],[0.,0.,1.]])
    rgb,depth=render(xyz,[(1,2,3),(4,5,6)],K,(50,50))
    assert depth[25,25]==pytest.approx(1.)
    assert tuple(rgb[25,25])==(1,2,3)
    bundle,_,_=sample_scene()
    visibility=MeshVisibility('chair')
    visibility.prepare(bundle)
    assert visibility.bearing((-1.,0.),0.) is None
    assert visibility.bearing((.5,0.),0.) is not None


def test_remaining_route_changes_on_replan_and_travel_is_continuous():
    p=RouteProgress()
    def plan(points):return RoutePlan([],points,None,'0',0,0,0,False)
    p.set_route(plan([(0,0),(1,0),(2,0)]))
    p.observe((0,0,0),1)
    first=p.observe((.2,0,0),1)
    p.set_route(plan([(.2,0),(.2,1)]))
    next=p.observe((.2,.2,0),1)
    assert first['remaining_route_m']==pytest.approx(1.8)
    assert next['travelled_m']==pytest.approx(.4) and next['remaining_route_m']==pytest.approx(.8)
    assert next['route_version']==2


def test_three_policy_replays_share_truth_and_budget():
    filename=Path(__file__).resolve().parents[1]/'scripts/replay_dual_map.py'
    mod=runpy.run_path(str(filename))
    for case in mod['CASES']:
        for policy in mod['POLICIES']:
            row=mod['run_case'](case,policy)
            assert row['checks']<=3
            assert not row['false_accept'] and not row['false_reject']
            if case in {'occluded','pose_offset','wrong_floor'}:
                assert not row['map_revisions']
            if case=='target_moved':
                assert len(row['map_revisions'])==1


def test_physical_fixtures_have_valid_event_actions():
    filename=Path(__file__).resolve().parents[1]/'scripts/accept_dual_map.py'
    fixture=runpy.run_path(str(filename))['fixture']
    for name in ('doors','move','blocked'):
        _,_,_,_,events,_=fixture(name)
        assert events
        assert all(e.action in {'appear','move','remove'} for e in events)
    _,_,_,_,events,_=fixture('move')
    assert all(e.id=='chair' for e in events)


def test_wrong_floor_from_landmarks_is_not_accepted():
    from types import SimpleNamespace
    _,grid,_=sample_scene()
    from copy import deepcopy
    upper=deepcopy(grid); upper.floor='1'; upper.z=.8
    def tag(x,y,z):
        p=np.eye(4); p[:3,3]=[x,y,z]
        return p
    observer=SimpleNamespace(
        landmarks={1:Landmark(1,.18,'1',tag(1.,0.,1.1)),2:Landmark(2,.18,'1',tag(1.,.3,1.1))},
        detect=lambda _: {1:tag(1.,0.,.3),2:tag(1.,.3,.3)})
    provider=SemanticPoseProvider({'0':grid,'1':upper},[0.,0.,0.],'0',observer)
    provider.localizer=lambda *args: SimpleNamespace(
        status='matched',residual=.01,scan_match=lambda _:None,pose=np.zeros(3))
    obs=SimpleNamespace(timestamp=0.,rgbd=SimpleNamespace(id='frame',time=0.))
    pose=provider.update(obs,expected_floor='0')
    assert pose.status=='ambiguous' and pose.floor=='0'
