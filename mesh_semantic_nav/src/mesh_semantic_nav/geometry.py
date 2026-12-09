"""Conservative 2.5D support/body sweeps from triangle geometry (no convex-room hull)."""
import math
import numpy as np
import shapely
from shapely.geometry import Polygon, LineString, GeometryCollection, box
from shapely.ops import polygonize
from .types import Grid


def clip_z(poly, z, above):
    out = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        pin, qin = (p[2] >= z, q[2] >= z) if above else (p[2] <= z, q[2] <= z)
        if pin: out.append(p)
        if pin != qin:
            out.append(p + (q-p) * ((z-p[2]) / (q[2]-p[2])))
    return np.asarray(out)


def projected_union(triangles, low=-np.inf, high=np.inf):
    if not len(triangles): return GeometryCollection()
    triangles = triangles[(triangles[:, :, 2].max(1) >= low) & (triangles[:, :, 2].min(1) <= high)]
    inside = (triangles[:, :, 2].min(1) >= low) & (triangles[:, :, 2].max(1) <= high)
    raw = triangles[inside, :, :2]
    shapes = []
    if len(raw):
        # Degenerate projections (vertical walls, glass) must not disappear.
        aa, bb = raw[:, 1]-raw[:, 0], raw[:, 2]-raw[:, 0]
        areas = np.abs(aa[:, 0]*bb[:, 1]-aa[:, 1]*bb[:, 0])
        if (areas > 1e-12).any(): shapes.extend(shapely.polygons(raw[areas > 1e-12]))
        if (areas <= 1e-12).any(): shapes.extend(shapely.linestrings(raw[areas <= 1e-12]))
    for tri in triangles[~inside]:
        p = clip_z(tri, low, True)
        if len(p): p = clip_z(p, high, False)
        if len(p) >= 3:
            shape = Polygon(p[:, :2])
            shapes.append(shape if shape.area > 1e-12 else LineString(p[:, :2]))
        elif len(p) == 2: shapes.append(LineString(p[:, :2]))
    # A clipped closed solid may have ONLY vertical side projections. Fill its
    # cut-plane cross-sections, preserving nested holes by an even/odd test.
    # This does not replace furniture by its convex hull.
    for z in (low, high):
        if not np.isfinite(z): continue
        segments = []
        for tri in triangles[(triangles[:,:,2].min(1) < z) & (triangles[:,:,2].max(1) > z)]:
            crossing = []
            for p, q in zip(tri, np.roll(tri,-1,axis=0)):
                if (p[2] < z) != (q[2] < z): crossing.append((p+(q-p)*((z-p[2])/(q[2]-p[2])))[:2])
            if len(crossing)==2 and np.linalg.norm(crossing[0]-crossing[1]) > 1e-10: segments.append(crossing)
        if segments:
            segments = np.round(np.asarray(segments), 8)
            lines = shapely.union_all(shapely.linestrings(segments))
            for polygon in polygonize(lines):
                probe = polygon.representative_point(); x, y = probe.x, probe.y
                a, b = segments[:,0], segments[:,1]
                selected = (a[:,1] > y) != (b[:,1] > y)
                a,b = a[selected],b[selected]
                crossings = a[:,0]+(y-a[:,1])*(b[:,0]-a[:,0])/(b[:,1]-a[:,1])
                if np.count_nonzero(crossings > x) % 2: shapes.append(polygon)
    if not shapes: return GeometryCollection()
    # Batching bounds GEOS temporary memory on highly tessellated furniture.
    chunks = [shapely.union_all(shapes[i:i+4096]) for i in range(0, len(shapes), 4096)]
    return shapely.union_all(chunks)


class GeometryStore:
    def __init__(self, bundle):
        self.bundle = bundle
        self.footprints = {}
        self.evaluations = 0

    def footprint(self, entity_id, mode='mesh'):
        e = self.bundle.entity(entity_id)
        key = (entity_id, e.version, mode)
        if key not in self.footprints:
            tris = self.bundle.triangles_for(entity_id)
            if not len(tris): raise ValueError('Entity has no geometry: ' + entity_id)
            if mode == 'bbox':
                lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
                result = box(lo[0], lo[1], hi[0], hi[1])
            else: result = projected_union(tris)
            self.footprints[key] = result
            self.evaluations += 1
        return self.footprints[key]


def build_grid(bundle, floor_id, profile, resolution=.05, *, track_movable=False):
    floor = next(f for f in bundle.floors if f.id == floor_id)
    surface = []
    for eid in floor.entity_ids:
        tri = bundle.triangles_for(eid)
        # Flat floor tops only. Ramps/stairs are separately capability-gated links.
        select = np.max(np.abs(tri[:, :, 2] - floor.z), axis=1) < .02
        surface.append(projected_union(tri[select]))
    support = shapely.union_all(surface)
    if support.is_empty: raise ValueError('No annotated floor surface at stated elevation')
    radius = profile.radius + profile.margin
    # Whole footprint must be supported; circumscribed envelope permits any heading.
    safe_support = support.buffer(-radius)
    obstacle = shapely.union_all([projected_union(bundle.triangles_for(e.id),
                 floor.z + profile.support_clearance, floor.z + profile.height) for e in bundle.entities
                 if not (track_movable and e.properties.get('movable'))])
    # Half-cell diagonal certifies the complete raster cell, not just its center.
    cell_margin = resolution / math.sqrt(2)
    occupied = obstacle.buffer(radius + cell_margin)
    safe_support = safe_support.buffer(-cell_margin)
    minx, miny, maxx, maxy = support.bounds
    shape = (math.ceil((maxy-miny)/resolution), math.ceil((maxx-minx)/resolution))
    grid = Grid((minx, miny), resolution, np.zeros(shape, bool), np.zeros(shape, bool), floor_id, floor.z)
    x, y = grid.centers()
    pts = shapely.points(x, y)
    grid.supported = shapely.covers(safe_support, pts)
    grid.static_blocked = shapely.intersects(occupied, pts)
    grid.raw_obstacles = shapely.intersects(obstacle.buffer(cell_margin), pts)
    if track_movable:
        from .revalidation import Revalidation
        grid.entity_blocked = Revalidation.movable_mask(bundle, grid, profile)
    return grid


def segment_free(grid, a, b):
    distance = np.linalg.norm(np.asarray(b)-a)
    points = np.linspace(a, b, max(2, int(np.ceil(distance / (grid.resolution/3)))+1))
    free = grid.free
    for point in points:
        r, c = grid.cell(point)
        if not (0 <= r < free.shape[0] and 0 <= c < free.shape[1] and free[r, c]): return False
    return True
