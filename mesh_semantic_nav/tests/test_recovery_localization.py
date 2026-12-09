import numpy as np
from mesh_semantic_nav.types import Grid,Observation
from mesh_semantic_nav.fixtures import fixture_profile,room,two_floor
from mesh_semantic_nav.dynamics import EvidenceMap,Breadcrumbs
from mesh_semantic_nav.localization import SensorNoise,Localization,StanceOdometry
from mesh_semantic_nav.multifloor import ElevatorController,record_capability,floor_route
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.types import GoalIntent


def observation(t,ranges):
    return Observation(t,(1.,1.),0.,np.array([0.]),np.array(ranges),4.,{})


def test_dynamic_clear_cannot_delete_static_wall():
    static=np.zeros((10,20),bool); static[:,10]=True
    g=Grid((0,0),.1,np.ones_like(static),static)
    evidence=EvidenceMap(g,fixture_profile())
    evidence.observe(observation(0,[.5]),np.array([.15,.55,0.]))
    assert g.dynamic_blocked.any()
    evidence.observe(observation(.1,[3.]),np.array([.15,.55,0.]))
    evidence.observe(observation(.2,[3.]),np.array([.15,.55,0.]))
    assert not g.free[:,10].any()
    assert g.static_blocked[:,10].all()


def test_duplicate_scan_is_not_independent_clear_evidence():
    g=Grid((0,0),.1,np.ones((10,20),bool),np.zeros((10,20),bool))
    e=EvidenceMap(g,fixture_profile()); pose=np.array([.15,.55,0.])
    e.observe(observation(0,[.5]),pose)
    e.observe(observation(.1,[3.]),pose)
    before=e.occupied.copy(); e.observe(observation(.1,[3.]),pose)
    assert np.array_equal(before,e.occupied) and e.occupied.any()
    e.observe(observation(.2,[3.]),pose); assert not e.occupied.any()


def test_connectivity_refresh_after_remote_cut():
    b=room(); g=Grid((-4,-3),.1,np.ones((60,80),bool),np.zeros((60,80),bool))
    c=RegionCompiler(b,fixture_profile(),indexed=True)
    intent=GoalIntent('resolved',{'op':'near','anchors':['cabinet']})
    before=c.compile(intent,g,(10,10)); assert before.reachable.any()
    g.dynamic_blocked[:,40]=True; g.version+=1
    after=c.compile(intent,g,(10,10))
    assert after.semantic.any() and not after.reachable.any()
    assert c.hits==1


def test_seeded_sensor_odometry_not_pose_noise():
    o=observation(.1,[2.]); a=SensorNoise(12); b=SensorNoise(12)
    aa,bb=a.apply(o),b.apply(o)
    assert aa.oracle_pose is None
    assert aa.wheel_rates==bb.wheel_rates and np.array_equal(aa.scan_ranges,bb.scan_ranges)
    g=Grid((0,0),.1,np.ones((10,10),bool),np.zeros((10,10),bool))
    est=Localization(g,[.2,.2,0],match=False)
    est.update(observation(0,[2.])); p=est.update(observation(.1,[2.]))
    assert abs(p[0]-.203)<1e-8
    foot=StanceOdometry(); feet=np.array([[.2,.2,-.3],[-.2,.2,-.3]])
    foot.update(feet,[True,True],[0,0,0],.1)
    v=foot.update(feet-np.array([.01,0,0]),[True,True],[0,0,0],.1)
    assert np.allclose(v,[.1,0,0])


def test_capability_rejects_uncalibrated_stairs():
    b=two_floor(); p=fixture_profile()
    for link in b.connections: link.verified=True
    assert floor_route(b,p,'0','1')==[]
    assert not record_capability(p,'stairs',[{'arrived':True,'physical_steps':0}],{'step_height_m':.08})
    record_capability(p,'ramp',[{'arrived':True,'physical_steps':100}],{'slope_deg':10})
    assert floor_route(b,p,'0','1')[0][0]=='ramp01'


def test_elevator_state_machine_only_actuates_platform():
    class Recorder:
        def __init__(self): self.commands=[]
        def set_elevator_actuators(self,z,opening): self.commands.append((z,opening))
    motor=Recorder(); lift=ElevatorController(motor); lift.request(.8,0)
    states=[]
    for i in range(200):
        phase=lift.state.phase
        occupied=phase not in {'waiting','opening','leaving','complete'}
        lift.update(i*.1,.1,occupied,True); states.append(lift.state.phase)
    assert lift.state.phase=='complete'
    assert {'entering','closing','moving','arrival_opening','leaving'}<=set(states)
    assert max(abs(b[0]-a[0]) for a,b in zip(motor.commands,motor.commands[1:]))<=.010001
