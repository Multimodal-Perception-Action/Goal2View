"""Deterministic geometry fixtures, never substituted for real-scene evidence."""
import numpy as np
from .bundle import MapBundle
from .types import Entity, Floor, Connection, RobotProfile


class MeshBuilder:
    def __init__(self): self.vertices=[]; self.triangles=[]; self.face_entities=[]; self.entities=[]

    def add(self, eid, vertices, triangles, label=None, aliases=(), yaw=None, floor='0', properties=None):
        base = len(self.vertices)
        self.vertices.extend(np.asarray(vertices).tolist())
        self.triangles.extend((np.asarray(triangles)+base).tolist())
        self.face_entities.extend([len(self.entities)]*len(triangles))
        self.entities.append(Entity(eid, label or eid, list(aliases), floor, yaw, properties=properties or {}))

    def box(self, eid, center, size, **kwargs):
        center, size = np.asarray(center), np.asarray(size)
        vertices = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*size/2+center
        faces = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        self.add(eid, vertices, faces, **kwargs)

    def ramp(self, eid, x0, x1, y0, y1, z0, z1):
        self.add(eid, [[x0,y0,z0],[x1,y0,z1],[x1,y1,z1],[x0,y1,z0],
                       [x0,y0,z0-.1],[x1,y0,z1-.1],[x1,y1,z1-.1],[x0,y1,z0-.1]],
                 [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],
                  [1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]])

    def bundle(self, floors, connections=()):
        return MapBundle(self.vertices, self.triangles, self.face_entities, self.entities, floors, connections,
                         {'source': 'programmatic_fixture', 'geometry_version': 1})


def room():
    b = MeshBuilder()
    b.box('floor', [0,0,-.05], [8,6,.1])
    b.box('table', [0,0,.5], [1.8,.8,1.], label='桌子', aliases=['table', '茶桌'], yaw=0)
    b.box('chair', [-1.5,0,.3], [.5,.5,.6], label='椅子', aliases=['chair'], yaw=np.pi)
    b.box('cabinet', [2.5,1.8,.8], [1.,.5,1.6], label='柜子', aliases=['cabinet'])
    b.box('wall', [0,2.95,1.], [8,.1,2.])
    b.box('glass', [-3.95,0,1.], [.02,6,2.])
    # Suspended object: no body-band overlap for the small fixture robot.
    b.box('hanging', [2,-1,2.], [1,1,.2])
    return b.bundle([Floor('0', 0., ['floor'])])


def _upper_slab(builder, rise, ramp_run, stairs_end):
    """Generate the union boundary of the fixture's coplanar slabs."""
    parts = [(ramp_run, -4., ramp_run+4., 4.), (-1.3, 2.1, ramp_run, 3.5)]
    if stairs_end < ramp_run:
        parts.append((stairs_end, -.6, ramp_run, .6))
    xs = sorted({x for a, _, b, _ in parts for x in (a, b)})
    ys = sorted({y for _, a, _, b in parts for y in (a, b)})
    cells = {(i, j) for i, (x0, x1) in enumerate(zip(xs, xs[1:]))
             for j, (y0, y1) in enumerate(zip(ys, ys[1:]))
             if any(a <= x0 and x1 <= c and b <= y0 and y1 <= d for a, b, c, d in parts)}
    n = len(xs)*len(ys)
    vertices = [(x, y, z) for z in (rise-.1, rise) for x in xs for y in ys]
    faces = []
    for i, j in sorted(cells):
        a = i*len(ys)+j
        b = a+len(ys)
        c, d = b+1, a+1
        faces.extend([(a, c, b), (a, d, c), (a+n, b+n, c+n), (a+n, c+n, d+n)])
        for u, v, adjacent in [(a, b, (i, j-1)), (b, c, (i+1, j)),
                               (c, d, (i, j+1)), (d, a, (i-1, j))]:
            if adjacent not in cells:
                faces.extend([(u, v, v+n), (u, v+n, u+n)])
    used, indices = np.unique(faces, return_inverse=True)
    builder.add('floor1', np.asarray(vertices)[used], indices.reshape(-1, 3), floor='1')


def two_floor(rise=.8, stair_height=.08, ramp_run=6., *, stitched_landing=False):
    b = MeshBuilder()
    b.box('floor0', [-2,0,-.05], [4,8,.1], floor='0')
    count = int(np.ceil(rise/stair_height)); tread=.3
    if stitched_landing:
        _upper_slab(b, rise, ramp_run, count*tread)
    else:
        b.box('floor1', [ramp_run+2,0,rise-.05], [4,8,.1], floor='1')
    b.ramp('ramp', 0, ramp_run, -3.5, -2., 0, rise)
    for i in range(count):
        h = rise*(i+1)/count
        b.box(f'step{i}', [(i+.5)*tread,0,h/2], [tread,1.2,h])
    if not stitched_landing and count*tread < ramp_run:
        b.box('stairs_landing', [(count*tread+ramp_run)/2,0,rise-.05], [ramp_run-count*tread,1.2,.1], floor='1')
    b.box('desk', [ramp_run+2,0,rise+.5], [1,.6,1.], label='服务台', aliases=['前台', 'reception'], yaw=np.pi, floor='1', properties={'source':'explicit_fixture_label'})
    # Elevator shaft is beside the lower floor. Its top landing connects to an
    # overhead bridge. Platform/doors are dynamic USD bodies, not static mesh.
    if not stitched_landing:
        b.box('elevator_bridge', [(ramp_run-1.3)/2,2.8,rise-.05], [ramp_run+1.3,1.4,.1], floor='1')
    connections = [
        Connection('ramp01','ramp','0','1',[-.8,-2.75,0],[ramp_run+.8,-2.75,rise], {'slope_deg':float(np.degrees(np.arctan2(rise,ramp_run)))}, ['ramp']),
        Connection('stairs01','stairs','0','1',[-.8,0,0],[ramp_run+.8,0,rise], {'step_height_m':rise/count,'tread_m':tread}, [f'step{i}' for i in range(count)]),
        Connection('elevator01','elevator','0','1',[-.9,2.8,0],[-.9,2.8,rise], {'rise_m':rise}, []),
    ]
    upper_ids = ['floor1']
    if not stitched_landing:
        upper_ids.append('elevator_bridge')
        if count*tread < ramp_run:
            upper_ids.append('stairs_landing')
    bundle=b.bundle([Floor('0',0,['floor0']), Floor('1',rise,upper_ids)], connections)
    bundle.metadata['physical_elevator']={'center':[-2.,2.8],'lower':0.,'upper':rise}
    return bundle


def fixture_profile():
    return RobotProfile('unit_test_only', 'analytic_fixture', 'none', [[-.15,-.1],[.15,-.1],[.15,.1],[-.15,.1]],
                        .4,.04,'fixture_not_physics',1.,margin=.02)
