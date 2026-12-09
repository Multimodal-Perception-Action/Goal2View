"""Runtime adapters for the authors' frozen source and labeled static triangles."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import math
import magnum as mn
import numpy as np
import habitat_sim

SOURCES = Path(__file__).parent / "sources"

def source_functions(filename, names, env):
    module = ast.parse((SOURCES / filename).read_text())
    found = {node.name: node for node in ast.walk(module)
             if isinstance(node, ast.FunctionDef) and node.name in names}
    assert set(found) == set(names)
    src = "from __future__ import annotations\n" + "\n".join(ast.unparse(found[n]) for n in names)
    exec(compile(src, str(SOURCES / filename), "exec"), env)
    return [env[n] for n in names]

class StaticObject:
    pass

class StaticFurniture:
    def __init__(self, oid, lo, hi):
        self.object_id = self.sim_handle = oid
        self.center = mn.Vector3((lo+hi)/2)
        self.aabb = mn.Range3D(mn.Vector3(lo), mn.Vector3(hi))
        self.transformation = mn.Matrix4.identity_init()
        self.marker_sets = NS(has_taskset=lambda name: False)

class StaticPathfinder:
    def __init__(self, pf, start):
        self.pf = pf
        self.start = start
        self.is_loaded = pf.is_loaded

    def connected(self, point):
        path = habitat_sim.ShortestPath()
        path.requested_start, path.requested_end = self.start, np.asarray(point,'f4')
        return self.pf.find_path(path) and math.isfinite(path.geodesic_distance)

    def snap_point(self, target, island):
        point = self.pf.snap_point(np.asarray(target,'f4'))
        return mn.Vector3(point if np.isfinite(point).all() and self.connected(point) else [np.nan]*3)

    def get_random_navigable_point_near(self, circle_center, radius, island_index):
        p = self.pf.get_random_navigable_point_near(np.asarray(circle_center,'f4'), radius)
        return mn.Vector3(p if np.isfinite(p).all() and self.connected(p) else [np.nan]*3)

def first_hit(rays, origins, directions):
    return rays.scene.run(np.ascontiguousarray(origins,dtype='f4'),
                          np.ascontiguousarray(directions,dtype='f4'), output=1)

class StaticWorld:
    def __init__(self, pf, start, rays, obj):
        self.pathfinder=StaticPathfinder(pf,start)
        self._largest_indoor_island_idx=-1
        self.rays, self.obj = rays, obj
        self.dynamic_target=None
        self.kinematic_relationship_manager=None
        self.counts={'clear':0, 'target':0, 'occluder':0}
        self.cache={}

    def cast_ray(self, ray):
        origin=np.asarray(ray.origin,dtype='f4')
        direction=np.asarray(ray.direction,dtype='f4')
        h=first_hit(self.rays,origin[None],direction[None])
        face=int(h['primID'][0]); dist=float(h['tfar'][0])
        hit=face>=0
        owner=int(self.rays.owners[face]) if hit else -1
        kind=('clear' if not hit or dist>=1 else 'target' if owner==self.obj.object_id else 'occluder')
        self.counts[kind]+=1
        return NS(has_hits=lambda:hit,hits=[NS(object_id=owner,ray_distance=dist)] if hit else [])

def partnr(pf,start,rays,oid,lo,hi):
    # Frozen ObjectNav targets are represented as static furniture on the scene graph.
    obj=StaticFurniture(oid,lo,hi)
    sim=StaticWorld(pf,start,rays,obj)
    globals_={'np':np,'mn':mn,'habitat_sim':habitat_sim,'get_angle_to_pos':lambda v:math.atan2(-v[2],v[0]),
              'get_obj_from_handle':lambda sim,handle:sim.obj,
              'get_global_keypoints_from_object_id':lambda sim,oid:[sim.obj.center],
              'Object':StaticObject,'Receptacle':type('Receptacle',(),{}),'Floor':type('Floor',(),{}),
              'Room':type('Room',(),{}),'Furniture':StaticFurniture}
    snap,occ=source_functions('navmesh_utils.py', ['embodied_unoccluded_navmesh_snap','snap_point_is_occluded'],globals_)
    tries=[]
    def traced(**kw):
        out=snap(**kw)
        tries.append([bool(out[2]),None if out[0] is None else np.asarray(out[0]).tolist()])
        return out
    globals_['embodied_unoccluded_navmesh_snap']=traced
    method,=source_functions('oracle_nav_skill.py',['set_target'],globals_)
    graph=NS(get_node_from_name=lambda name:obj)
    env=NS(world_graph={0:graph},sim=sim)
    objctx=NS(env=env,agent_uid=0,target_is_set=False,articulated_agent=None,failed=False,get_agent_object_ids=lambda:([],[]))
    method(objctx, str(oid),env)
    p=sim.dynamic_target
    return (None if p is None else np.asarray(p,'f4'),
            dict(author_method="OracleNavSkill.set_target/Furniture",snap_attempts=len(tries),
                 tried=tries, ray_counts=sim.counts, failed=objctx.failed,
                 yaw=None if p is None else float(objctx.target_base_rot)))

class ViewExpert:
    def __init__(self, rays):
        self.rays=rays
        # Locked lower-resolution transfer to ObjectNav's existing benchmark camera.
        self.size=64
        self.angles=list(range(-180,180,30))
        self.iou,=source_functions('house3d.py',['_compute_iou'],{'np':np})
        self.cache={}
        self.hits=0

    def choose(self,pts,oid,lo,hi,hfov,vfov):
        if not len(pts):return None, dict(scores=[],yaws=[],pixel_size=self.size)
        scores=[]; yaws=[]
        for p in pts:
            key=(int(oid),p.tobytes())
            if key not in self.cache:
                self.cache[key]=self.score(p,oid,lo,hi,hfov,vfov)
            score,yaw=self.cache[key]
            scores.append(score);yaws.append(yaw)
        index=int((-np.asarray(scores)).argsort()[0])
        return index,dict(scores=scores,yaws=yaws,pixel_size=self.size)

    def score(self,p,oid,lo,hi,hfov,vfov):
        s=self.size
        origin=p.astype('f4').copy();origin[1]+=1.0
        ax=(2*(np.arange(s)+.5)/s-1)*np.tan(hfov/2)
        ay=(1-2*(np.arange(s)+.5)/s)*np.tan(vfov/2)
        xx,yy=np.meshgrid(ax,ay)
        best=-1.;best_yaw=None
        for yaw in self.angles:
            a=np.deg2rad(yaw)
            forward=np.array([np.cos(a),0,np.sin(a)])
            right=np.array([-np.sin(a),0,np.cos(a)])
            directions=forward+xx.reshape(-1,1)*right
            directions[:,1]=yy.ravel()
            # Exact ray-box broad phase: a ray missing the fixed instance AABB cannot hit it.
            with np.errstate(divide='ignore', invalid='ignore'):
                t0=(lo-origin)/directions
                t1=(hi-origin)/directions
            near=np.minimum(t0,t1).max(axis=1)
            far=np.maximum(t0,t1).min(axis=1)
            possible=(far>=np.maximum(near,0)) | np.isnan(near) | np.isnan(far)
            mask=np.zeros(s*s,dtype=bool)
            if possible.any():
                h=first_hit(self.rays,np.broadcast_to(origin,(int(possible.sum()),3)),directions[possible])
                ids=h['primID']
                ok=ids>=0
                mask[np.flatnonzero(possible)[ok]]=self.rays.owners[ids[ok]]==oid
            val=float(self.iou(self,mask.reshape(s,s)))
            if val>best:
                best,best_yaw=val,yaw
        return best,best_yaw

