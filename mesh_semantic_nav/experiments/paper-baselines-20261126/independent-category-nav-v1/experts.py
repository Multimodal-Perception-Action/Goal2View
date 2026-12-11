"""Independent station proposals. Inputs: labeled triangles, the category catalog and the NavMesh."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure
from authors import partnr
from native_view import NativeViewExpert
from endpoints import load_ok_cost
from common import atomic, seed
import habitat_sim


def geodesic(pf, start, point):
    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(start, 'f4')
    path.requested_end = np.asarray(point, 'f4')
    return float(path.geodesic_distance) if pf.find_path(path) else math.inf


class Experts:
    def __init__(self, root, dataset, scene, pf, maps, camera, geometry):
        self.pf = pf
        self.root = root/'proposals'/dataset/scene
        self.scene = scene
        self.camera = camera
        self.rays, self.v, self.f = geometry
        order = np.argsort(self.rays.owners, kind='stable')
        ids, counts = np.unique(self.rays.owners[order], return_counts=True)
        self.faces = dict(zip(ids, np.split(order, np.cumsum(counts)[:-1])))
        items = json.loads((maps/(scene+'.json')).read_bytes())['entities']
        self.categories = {}
        for ent in items:
            self.categories.setdefault(ent['category'], set()).add(int(ent['node_id']))
        self.viewer = NativeViewExpert(self.rays, 224)
        self.ok = load_ok_cost()()
        self.ok.heuristic = 'euclidean'
        lo, hi = pf.get_bounds()
        self.origin = np.array(lo)[[0,2]]
        self.view_grid = float(max(np.array(hi)[[0,2]]-self.origin)/500)
        self.layers = {}
        self.memo = {}

    def floor_slices(self, lo, hi, island, res):
        # Snap at and around the physical instance on every plausible observer level.
        # Floor slices are rasterized directly by Habitat. The global path query below
        # independently checks reachability including cross-floor routes.
        span = np.maximum((hi-lo)[[0,2]]*.5, .28)
        center = (lo+hi)/2
        heights = set()
        for dy in (0., -.65, -1.4, -2.1, .15):
            for ix, iz in ((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)):
                xyz = np.array([center[0]+ix*span[0], lo[1]+dy, center[2]+iz*span[1]], 'f4')
                point = self.pf.snap_point(xyz)
                if (np.isfinite(point).all() and self.pf.get_island(point)==island
                    and lo[1]-2.5 <= point[1] <= hi[1]+.25):
                    heights.add(round(float(point[1])/.1))
        for h in sorted(heights):
            key = (h,res)
            if key not in self.layers:
                self.layers[key] = self.pf.get_topdown_view(res,h*.1)
            yield h*.1, self.layers[key]

    def point(self, col, row, y, res, island):
        x,z = self.origin+(np.array([col,row])+.5)*res
        p = self.pf.snap_point(np.array([x,y,z],'f4'))
        if (np.isfinite(p).all() and self.pf.get_island(p)==island
            and abs(p[1]-y)<.55 and np.linalg.norm(p[[0,2]]-[x,z])<=res*.8):
            return p
        return None

    def view_proposal(self, oid, lo, hi, island, rng):
        res = self.view_grid
        bottom = np.floor((lo[[0,2]]-self.origin)/res).astype(int)
        top = np.floor((hi[[0,2]]-self.origin)/res).astype(int)
        cloud = {}
        for y, grid in self.floor_slices(lo,hi,island,res):
            # Expand through the actual free-space raster for ten 4-connected steps.
            # Grow the seed search if the closest valid ground is outside the footprint.
            for pad in (16,32,64):
                x0,z0 = np.maximum(0,bottom-pad)
                x1,z1 = np.minimum(np.array(grid.shape[::-1])-1,top+pad)
                if x1<x0 or z1<z0:
                    continue
                free = grid[z0:z1+1,x0:x1+1]
                zz,xx = np.nonzero(free)
                if not len(xx):
                    continue
                x,z = xx+x0,zz+z0
                dx = np.maximum(0,np.maximum(bottom[0]-x,x-top[0]))
                dz = np.maximum(0,np.maximum(bottom[1]-z,z-top[1]))
                margin = math.ceil(float(np.hypot(dx,dz).min()))+1
                if pad<margin+10 and pad<64:
                    continue
                seeds = np.zeros_like(free,dtype=bool)
                keep = (dx<=margin)&(dz<=margin)
                seeds[zz[keep],xx[keep]]=True
                cross = generate_binary_structure(2,1)
                close = binary_dilation(seeds,cross,iterations=2,mask=free)
                ring = binary_dilation(close,cross,iterations=8,mask=free)&~close
                rz,rx = np.nonzero(ring)
                for row,col in zip(rz+z0,rx+x0):
                    cloud[(int(col),int(row),y)] = None
                break
        candidates=list(cloud)
        order=rng.permutation(len(candidates))
        points=[]
        seen=set()
        for k in order:
            col,row,y=candidates[int(k)]
            p=self.point(col,row,y,res,island)
            if p is None or p.tobytes() in seen:
                continue
            points.append(p)
            seen.add(p.tobytes())
            if len(points)==50:
                break
        if not points:
            return None, dict(sampled=0)
        points=np.array(points)
        gate=Path(__file__).resolve().parent/'fast-view-parity.json'
        if gate.is_file() or getattr(self,'check_fast',False):
            from fast_view import select
            idx,score,yaw=select(self.viewer,points,oid,lo,hi,*self.camera[1:])
            if getattr(self,'check_fast',False):
                ref,raw=self.viewer.choose(points,oid,lo,hi,*self.camera[1:])
                assert (idx,score,yaw)==(ref,raw['scores'][ref],raw['yaws'][ref])
                self.checked+=len(points)
        else:
            idx,info=self.viewer.choose(points,oid,lo,hi,*self.camera[1:])
            score=float(info['scores'][idx]);yaw=info['yaws'][idx]
        if score<=0:
            return None, dict(sampled=len(points),iou=score)
        return dict(point=points[idx].tolist(),yaw=math.radians(yaw),quality=score), dict(sampled=len(points),iou=score)

    def ok_proposal(self, lo, hi, island):
        center=(lo+hi)/2
        res=.1
        goal=np.floor((center[[0,2]]-self.origin)/res).astype(int)
        best=None
        total=0
        for y,grid in self.floor_slices(lo,hi,island,res):
            self.ok.is_occ=~grid
            rows,cols=np.nonzero(grid)
            lower=np.hypot(cols-goal[0],rows-goal[1])
            # S1 is an admissible lower bound on S1+S2+S3. Visit in order;
            # this avoids scoring the entire floor for every piece of furniture.
            for j in np.argsort(lower,kind='stable'):
                if best is not None and lower[j]>best[0]+1e-8:
                    break
                cell=(int(cols[j]),int(rows[j]))
                p=self.point(*cell,y,res,island)
                if p is None:
                    continue
                total+=1
                cost=float(self.ok.compute_s1(goal,cell)+self.ok.compute_s2(goal,cell,8,4)+self.ok.compute_s3(cell,8,1))
                key=(cost,cell[0],cell[1],y)
                if best is None or key<best:
                    best=key
                    winner=p
        if best is None:
            return None, dict(scored=total)
        yaw=math.atan2(center[2]-winner[2],center[0]-winner[0])
        return dict(point=winner.tolist(),yaw=yaw,quality=-best[0]),dict(scored=total)

    def proposal(self,method,oid,island,start):
        key=(method,oid,island)
        if key in self.memo:
            return self.memo[key]
        path=self.root/method/(str(island)+'-'+str(oid)+'.json')
        if path.exists():
            val=json.loads(path.read_bytes())
            self.memo[key]=val
            return val
        tri=self.v[self.f[self.faces[oid]]]
        lo,hi=tri.min((0,1)),tri.max((0,1))
        center=(lo+hi)/2
        sd=seed('/'.join(map(str,(self.scene,method,oid,island))))
        if method=='partnr':
            np.random.seed(sd)
            self.pf.seed(sd)
            p,detail=partnr(self.pf,start,self.rays,oid,lo,hi)
            hit=None if p is None else dict(point=p.tolist(),yaw=detail['yaw'],quality=0.)
        elif method=='mt_eqa':
            hit,detail=self.view_proposal(oid,lo,hi,island,np.random.default_rng(sd))
        elif method=='ok_robot':
            hit,detail=self.ok_proposal(lo,hi,island)
        elif method=='habitat_snap':
            p=self.pf.snap_point(center.astype('f4'))
            hit=None if not np.isfinite(p).all() or self.pf.get_island(p)!=island else dict(point=p.tolist(),yaw=None,quality=0.)
            detail=dict(sampled=1)
        else:
            raise KeyError(method)
        val=dict(hit=hit,detail=detail,center=center.tolist(),seed=sd)
        atomic(path,json.dumps(val,allow_nan=False).encode())
        self.memo[key]=val
        return val

    def select(self,method,category,start):
        island=self.pf.get_island(start.astype('f4'))
        owners=sorted(self.categories.get(category,()))
        options=[]
        nominations=[]
        for oid in owners:
            if island<0 or oid not in self.faces:
                nominations.append([oid,None,None])
                continue
            prop=self.proposal(method,oid,island,start)
            hit=prop['hit']
            if hit is None:
                nominations.append([oid,None,None])
                continue
            d=geodesic(self.pf,start,hit['point'])
            if not math.isfinite(d):
                nominations.append([oid,hit['point'],None])
                continue
            nominations.append([oid,hit['point'],d])
            # Distance breaks ties in MT-EQA's visibility score. The furniture and
            # OK-Robot skills originally accept one entity; use the closest nominated
            # reachable pose to extend them to the category task.
            priority=-hit['quality'] if method=='mt_eqa' else 0.
            options.append((priority,d,oid,prop))
        if not options:
            return None,nominations
        _,_,oid,prop=min(options,key=lambda v:v[:3])
        return dict(oid=oid,center=prop['center'],**prop['hit']),nominations
