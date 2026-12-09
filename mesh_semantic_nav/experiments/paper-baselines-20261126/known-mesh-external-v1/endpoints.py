"""Matched-instance endpoint policies on known, annotated Habitat meshes."""
import ast
import hashlib
import math
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ("ok_robot", "bim_view", "dual_view")
PIXELS = (90, 68)


def load_ok_cost():
    repo = ROOT / "sources/ok-robot"
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != "174c742b6a1866a2da8f75a89e2c544bb77ab5f9":
        raise RuntimeError("OK-Robot source revision differs from frozen revision")
    path = repo / "ok-robot-navigation/a_star/astar.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AStarPlanner")
    names = {"compute_dis", "compute_s1", "compute_s2", "compute_s3",
             "compute_obstacle_punishment", "point_is_occupied"}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in cls.body} != names:
        raise RuntimeError("incomplete official score functions")
    cls.decorator_list, cls.bases, cls.keywords = [], [], []
    for node in cls.body:
        node.decorator_list = []
    ns = {"math":math, "np":np}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), ns)
    return ns["AStarPlanner"]


def capture_geometry(loader):
    import mesh_views
    old = mesh_views.TriangleMesh
    arrays = {}
    def capture(scene, vertices, faces):
        arrays["vertices"], arrays["faces"] = vertices, faces
        return old(scene, vertices, faces)
    mesh_views.TriangleMesh = capture
    try:
        rays = loader()
    finally:
        mesh_views.TriangleMesh = old
    return rays, arrays["vertices"], arrays["faces"]


class EndpointMap:
    def __init__(self, surface, vertices, faces, seed):
        self.surface, self.v, self.f = surface, vertices, faces
        self.seed = seed
        self.ok = load_ok_cost()()
        self.ok.heuristic = "euclidean"
        self.grids = {}
        self.groups = {}
        self.centers = {}
        self.surface.sample()
        order = np.argsort(surface.rays.owners, kind="stable")
        ids, counts = np.unique(surface.rays.owners[order], return_counts=True)
        self.faces = dict(zip(ids, np.split(order, np.cumsum(counts)[:-1])))

    def grid(self, y):
        height = round(float(y) / .1)
        if height not in self.grids:
            self.grids[height] = ~self.surface.pf.get_topdown_view(.1, height * .1)
        return self.grids[height]

    def grid_xy(self, xz):
        return tuple(np.floor((xz - self.surface.origin) / .1).astype(int))

    def build(self, oid):
        tri = self.v[self.f[self.faces[oid]]]
        lo, hi = tri.min((0,1)), tri.max((0,1))
        center = (lo + hi) / 2
        self.centers[oid] = center
        s = self.surface
        ids = np.array(sorted(s.tree.query_ball_point(center[[0,2]], 6.0)), dtype=int)
        pts = s.points[ids]
        good = (pts[:,1] >= lo[1]-2.1) & (pts[:,1] <= hi[1]+.3)
        pts = pts[good]
        area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]),axis=1)
        rng = np.random.default_rng((self.seed + int(oid)) % 2**32)
        triangles = tri[rng.choice(len(tri), 256, p=area.astype(float)/area.sum(dtype=float))]
        u = np.sqrt(rng.random(256)); v = rng.random(256)
        samples = triangles[:,0]*(1-u[:,None])+triangles[:,1]*(u*(1-v))[:,None]+triangles[:,2]*(u*v)[:,None]
        if not len(pts):
            return {}
        # Keep a common, geometry-only pool, balancing near and far positions.
        # Stratify by connected component before sampling to retain isolated copies.
        pf = s.pf
        islands = np.array([pf.get_island(p.astype("f4")) for p in pts])
        out = {}
        for island in np.unique(islands):
            cloud = pts[islands == island]
            if not len(cloud): continue
            # Deterministic close approaches plus uniform candidates up to 6 metres.
            nearest = np.linalg.norm(cloud[:,[0,2]]-center[[0,2]], axis=1)
            near = np.flatnonzero(nearest <= max(1.2, nearest.min()+.75))
            near_sel = rng.choice(near, min(64,len(near)), replace=False)
            rest = np.setdiff1d(np.arange(len(cloud)), near_sel)
            far_sel = rng.choice(rest, min(100-len(near_sel),len(rest)), replace=False)
            candidate = cloud[np.sort(np.r_[near_sel,far_sel])].astype("f4")
            endpoint = self.grid_xy(center[[0,2]])
            costs = []
            for pos in candidate:
                self.ok.is_occ = self.grid(pos[1])
                cell = self.grid_xy(pos[[0,2]])
                costs.append(float(self.ok.compute_s1(endpoint,cell)+self.ok.compute_s2(endpoint,cell,8,4)
                                   +self.ok.compute_s3(cell,8,1)))
            eyes = candidate.copy()
            eyes[:,1] += s.camera[0]
            vis, _ = s.rays.measure(eyes, oid, hfov=s.camera[1], vfov=s.camera[2])
            bim = np.array([self.bim_score(eye, center, samples, lo, hi, oid) for eye in eyes])
            out[int(island)] = (candidate, np.asarray(costs), bim, vis)
        return out

    def bim_score(self, eye, center, samples, lo, hi, oid):
        # Fixed Habitat horizontal camera. Intersect rays only in the target
        # bounding-box projection; the denominator is always the entire image.
        dr = center-eye
        yaw = math.atan2(dr[2], dr[0])
        forward = np.array([math.cos(yaw),0,math.sin(yaw)])
        right = np.array([-math.sin(yaw),0,math.cos(yaw)])
        hf, vf = [math.tan(x/2) for x in self.surface.camera[1:]]
        pts = samples-eye
        depth = pts @ forward
        fit = np.all((depth>0) & (abs(pts @ right)<=hf*depth) & (abs(pts[:,1])<=vf*depth))
        corners = np.array([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]])-eye
        d = corners @ forward
        w,h = PIXELS
        left,top,r,bottom = 0,0,w,h
        if np.max(d) <= 0: return 0.
        if np.min(d) > 0:
            xp = (1+corners @ right/(hf*d))*w/2
            yp = (1+corners[:,1]/(vf*d))*h/2
            left,r=max(0,math.floor(xp.min())),min(w,math.ceil(xp.max()))
            top,bottom=max(0,math.floor(yp.min())),min(h,math.ceil(yp.max()))
        if r<=left or bottom<=top:return float(fit)
        yy,xx=np.mgrid[top:bottom,left:r]
        dirs=forward+(((xx.ravel()+.5)*2/w-1)*hf)[:,None]*right
        dirs[:,1]=((yy.ravel()+.5)*2/h-1)*vf
        dirs=np.ascontiguousarray(dirs,dtype="f4")
        start=np.ascontiguousarray(np.broadcast_to(eye,dirs.shape),dtype="f4")
        hit=self.surface.rays.scene.run(start,dirs,output=1)["primID"]
        count=np.count_nonzero((hit>=0)&(self.surface.rays.owners[np.maximum(hit,0)]==oid))
        return float(fit)+count/(w*h)

    def choices(self, category, start):
        from habitat_sim import MultiGoalShortestPath
        island = self.surface.pf.get_island(start.astype("f4"))
        options = []
        for entity in self.surface.entities:
            if entity["category"] != category:continue
            oid = int(entity["node_id"])
            if oid not in self.faces or oid not in self.surface.rays.samples:continue
            if oid not in self.groups:self.groups[oid]=self.build(oid)
            if island not in self.groups[oid]:continue
            pts,ok,bim,vis = self.groups[oid][island]
            path = MultiGoalShortestPath()
            radii=np.linalg.norm(pts[:,[0,2]]-self.centers[oid][[0,2]],axis=1)
            path.requested_start=start.astype("f4"); path.requested_ends=pts[radii<=radii.min()+.35]
            if self.surface.pf.find_path(path):
                options.append((float(path.geodesic_distance),oid))
        if not options:return None,{},0
        _, oid = min(options)
        pts,ok,bim,vis=self.groups[oid][island]
        def shortest(indices):
            if not len(indices):return None
            path=MultiGoalShortestPath()
            path.requested_start=start.astype("f4");path.requested_ends=pts[indices]
            if not self.surface.pf.find_path(path):return None
            return pts[indices[path.closest_end_point_index]].tolist()
        return oid,{"ok_robot":shortest(np.flatnonzero(np.isclose(ok,ok.min(),rtol=0,atol=1e-8))),
                    "bim_view":shortest(np.flatnonzero(bim==bim.max())),
                    "dual_view":shortest(np.flatnonzero(vis>=max(4/48,.65*vis.max())))}, len(pts)
