import numpy as np
from mesh_semantic_nav.fixtures import room,fixture_profile
from mesh_semantic_nav.types import Grid,Connection
from mesh_semantic_nav.multifloor import grounded_floor_route,ElevatorController


def test_cross_floor_graph_rejects_unreachable_short_connector():
    bundle=room(); profile=fixture_profile(); profile.capabilities={'ramp':{'verified':True,'slope_deg':10.}}
    grids={f:Grid((0.,0.),1.,np.ones((8,8),bool),np.zeros((8,8),bool),f,float(f)*2) for f in ['0','1']}
    grids['0'].static_blocked[1:4,1:4]=True
    bundle.connections=[Connection('short','ramp','0','1',[2.5,2.5,0],[2.5,2.5,2],{'slope_deg':5.},verified=True),
                        Connection('long','ramp','0','1',[6.5,2.5,0],[6.5,2.5,2],{'slope_deg':5.},verified=True)]
    goals=np.zeros((8,8),bool); goals[6,6]=True
    route,cost=grounded_floor_route(bundle,profile,grids,'0',[.5,.5],'1',goals)
    assert route==[('long',True)] and np.isfinite(cost)
    assert grounded_floor_route(bundle,profile,grids,'0',[.5,.5],'1',goals,{'long'})[0] is None
    bundle.connections[1].verified=False
    assert grounded_floor_route(bundle,profile,grids,'0',[.5,.5],'1',goals)[0] is None


def test_completed_elevator_accepts_return_request():
    class Actuators:
        def set_elevator_actuators(self,z,door): pass
    lift=ElevatorController(Actuators()); lift.state.phase='complete'; lift.state.platform_z=.8
    lift.request(0.,12.)
    assert lift.state.phase=='waiting' and lift.state.platform_z==.8


def test_complete_instruction_grounds_destination_not_source_floor():
    from mesh_semantic_nav.fixtures import two_floor
    from mesh_semantic_nav.language import RuleParser
    parsed=RuleParser().parse('从一楼到二楼前台附近',two_floor())
    assert parsed.status=='resolved' and parsed.expression['anchors']==['desk']
    assert parsed.expression['floor']=='1'


def test_stitched_landing_preserves_surface_without_internal_vertical_faces():
    from shapely import Polygon
    from shapely.ops import unary_union
    from mesh_semantic_nav.fixtures import two_floor

    def supports(bundle):
        indices = [i for i, entity in enumerate(bundle.entities) if entity.id in bundle.floors[1].entity_ids]
        return bundle.vertices[bundle.triangles[np.isin(bundle.face_entities, indices)]]

    old, stitched = supports(two_floor()), supports(two_floor(stitched_landing=True))
    surface = lambda faces: unary_union([Polygon(t[:, :2]) for t in faces if np.allclose(t[:, 2], .8)])
    assert surface(old).symmetric_difference(surface(stitched)).area < 1e-9
    for face in stitched:
        if np.ptp(face[:, 2]) > 0. and np.allclose(face[:, 0], 6.):
            for lo, hi in ((2.1, 3.5), (-.6, .6)):
                assert min(hi, face[:, 1].max()) <= max(lo, face[:, 1].min()) + 1e-9
