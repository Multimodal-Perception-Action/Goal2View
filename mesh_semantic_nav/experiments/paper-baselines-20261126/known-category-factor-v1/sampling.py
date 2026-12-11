"""Run Habitat-Lab v0.3.3's own two source functions on a labelled static triangle mesh."""
import ast
from collections import defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Optional, List

import habitat_sim
import magnum as mn
import numpy as np

ROOT=Path(__file__).resolve().parent
MAX_PER_INSTANCE=32
MAX_PER_EPISODE=256

@lru_cache(None)
def original_functions():
    source=ROOT/"official/navmesh_utils.py"
    raw=source.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="c0bfa23cb23cf32f4bc9c3270258bff83fbb074780f37b2a299e3daf9e78be79"
    want={"snap_point_is_occluded","unoccluded_navmesh_snap"}
    nodes=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name in want]
    assert {n.name for n in nodes}==want
    space=dict(mn=mn,np=np,habitat_sim=habitat_sim,List=List,Optional=Optional)
    exec(compile(ast.Module(nodes,type_ignores=[]),str(source),"exec"),space)
    return space

class Hit:
    def __init__(self,owner,distance):
        self.object_id,self.ray_distance=int(owner),float(distance)

class Result:
    def __init__(self,hits): self.hits=hits
    def has_hits(self): return bool(self.hits)

class MeshRayBackend:
    """First hit is sufficient: ignored IDs are never passed to the upstream routine."""
    def __init__(self,rays):
        self.rays=rays
        self.calls=0
    def cast_ray(self,ray):
        self.calls+=1
        org=np.array(ray.origin,dtype="f4").reshape(1,3)
        vec=np.array(ray.direction,dtype="f4").reshape(1,3)
        out=self.rays.scene.run(org,vec,output=1)
        face=int(out["primID"][0])
        return Result([] if face<0 else [Hit(self.rays.owners[face],out["tfar"][0])])

def geom_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4],"big")%(2**31-1)

def limit_pool(items,seed):
    # All available instances have priority for their first candidate. A method's shortage never reduces the other's cap.
    rng=np.random.default_rng(seed)
    pools=[]
    for oid in sorted(items):
        pts=np.asarray(items[oid],dtype="f4").reshape(-1,3)
        if not len(pts):continue
        unique=np.unique(pts,axis=0)
        order=rng.permutation(len(unique))[:MAX_PER_INSTANCE]
        pools.append((oid,unique[order]))
    pools=[pools[i] for i in rng.permutation(len(pools))]
    pts,owners=[],[]
    for k in range(MAX_PER_INSTANCE):
        for oid,chunk in pools:
            if k<len(chunk) and len(pts)<MAX_PER_EPISODE:
                pts.append(chunk[k]);owners.append(oid)
    return np.asarray(pts,dtype="f4").reshape(-1,3),np.asarray(owners,dtype="i4")

class Pools:
    def __init__(self,surface,vertices,faces):
        self.surface=surface
        self.rays=MeshRayBackend(surface.rays)
        self.centers={}
        self.memo={}
        order=np.argsort(surface.rays.owners,kind="stable")
        ids,counts=np.unique(surface.rays.owners[order],return_counts=True)
        for owner,chunk in zip(ids,np.split(order,np.cumsum(counts)[:-1])):
            if owner not in surface.rays.samples:continue
            verts=vertices[faces[chunk]].reshape(-1,3)
            self.centers[int(owner)]=(verts.min(0)+verts.max(0))/2

    def alternatives(self,source,category,island):
        signature=(source,category,island)
        if signature in self.memo:return self.memo[signature],True
        s=self.surface
        items=defaultdict(list)
        input_ids=sorted(int(i["node_id"]) for i in s.entities if i["category"]==category)
        assert len(input_ids)==len(set(input_ids))
        probes={"calls":0,"anchors":0,"snap_fail":0}
        before=self.rays.calls
        seed=geom_seed(f"{s.scene}/{category}/{island}")
        if source=="dual":
            pts,owners,areas,_=s.goals(category)
            for oid in input_ids:
                items[oid]=pts[(owners==oid)&(areas==island)]
        else:
            snap=original_functions()["unoccluded_navmesh_snap"]
            for oid in input_ids:
                if oid not in self.centers:continue
                rng=np.random.default_rng(geom_seed(f"{s.scene}/{oid}/{island}"))
                samples=s.rays.samples[oid]
                anchors=[self.centers[oid],*samples[rng.choice(len(samples),min(len(samples),MAX_PER_INSTANCE-1),replace=False)]]
                for j,target in enumerate(anchors):
                    key=geom_seed(f"{s.scene}/{oid}/{island}/{j}")
                    s.pf.seed(key)
                    raw_snap=s.pf.snap_point(mn.Vector3(target),island)
                    probes["anchors"]+=1
                    if not np.isfinite(raw_snap).all():probes["snap_fail"]+=1;continue
                    p=snap(mn.Vector3(target),float(s.camera[0]),s.pf,self.rays,target_object_ids=[oid],island_id=island)
                    if p is not None:
                        p=np.asarray(p,"f4")
                        assert np.isfinite(p).all() and s.pf.get_island(p)==island
                        items[oid].append(p)
        pts,owners=limit_pool(items,seed)
        probes["calls"]=self.rays.calls-before
        probes["eligible_ids"]=input_ids
        probes["raw_unique"]=sum(len(np.unique(np.asarray(v).reshape(-1,3),axis=0)) for v in items.values())
        areas=np.full(len(pts),island,int)
        cells=defaultdict(list)
        for i,cell in enumerate(np.floor((pts[:,[0,2]]-s.origin)/s.res).astype(int)):
            cells[tuple(cell)].append(i)
        value=((pts,owners,areas,cells),probes)
        self.memo[signature]=value
        return value,False

