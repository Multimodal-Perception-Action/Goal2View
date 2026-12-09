"""Sample all walkable triangle layers, using the original horizontal map resolution."""
from pathlib import Path
import json
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from dual_map.hssd_policy import METRES_PER_PIXEL, NEAR_METRES

class Surface:
    def __init__(self,pf,maps,scene,rays,camera,step,turn,cache):
        self.pf,self.rays,self.camera,self.step,self.turn=pf,rays,camera,step,turn
        self.res=METRES_PER_PIXEL
        self.origin=np.asarray(pf.get_bounds()[0])[[0,2]]
        self.cache=cache/scene
        self.cache.mkdir(exist_ok=True,parents=True)
        self.maps,self.scene=maps,scene
        md=json.loads((maps/(scene+".json")).read_bytes())
        self.entities,self.sem_res=md["entities"],md["resolution"]
        self.points=None
        self.atlas={}

    def sample(self):
        if self.points is not None:return
        vertices=np.asarray(self.pf.build_navmesh_vertices(),dtype=float)
        indices=np.asarray(self.pf.build_navmesh_vertex_indices(),dtype=int).reshape(-1,3)
        tiles=[]
        for a,b,c in vertices[indices]:
            xz=np.stack([a[[0,2]],b[[0,2]],c[[0,2]]])
            lo=np.ceil((xz.min(0)-self.origin)/self.res-.5-1e-6).astype(int)
            hi=np.floor((xz.max(0)-self.origin)/self.res-.5+1e-6).astype(int)
            if np.any(hi<lo):continue
            u,v=xz[1]-xz[0],xz[2]-xz[0]
            det=u[0]*v[1]-u[1]*v[0]
            if abs(det)<1e-12:continue
            zz,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            dx=self.origin[0]+(xx+.5)*self.res-a[0]
            dz=self.origin[1]+(zz+.5)*self.res-a[2]
            m=(dx*v[1]-dz*v[0])/det
            n=(u[0]*dz-u[1]*dx)/det
            good=(m>=-1e-6)&(n>=-1e-6)&(m+n<=1.000001)
            y=a[1]+m[good]*(b[1]-a[1])+n[good]*(c[1]-a[1])
            tiles.append(np.column_stack([xx[good],np.rint(y*1000),zz[good]]).astype(np.int32))
        xyz=np.unique(np.concatenate(tiles),axis=0)
        self.points=xyz.astype(float)
        self.points[:,[0,2]]=self.origin+(xyz[:,[0,2]]+.5)*self.res
        self.points[:,1]/=1000
        self.tree=cKDTree(self.points[:,[0,2]])
        self.last_step=np.full(len(xyz),-1,dtype=np.int8)
        yaw=np.arange(round(2*np.pi/self.turn))*self.turn
        self.offsets=self.step*np.column_stack([np.cos(yaw),np.zeros_like(yaw),np.sin(yaw)])

    def can_approach(self,i):
        if self.last_step[i]<0:
            point=self.points[i].astype("f4")
            ok=False
            for offset in self.offsets:
                prev=self.pf.try_step_no_sliding(point,(point-offset).astype("f4"))
                if np.linalg.norm(prev[[0,2]]-(point-offset)[[0,2]])>.035:continue
                end=self.pf.try_step_no_sliding(prev,point)
                if np.linalg.norm(end-point)<.04:
                    ok=True
                    break
            self.last_step[i]=ok
        return bool(self.last_step[i])

    def build(self,category):
        self.sample()
        eyes,hfov,vfov=self.camera
        selected={}
        with np.load(self.maps/(self.scene+".npz")) as data:
            for item in self.entities:
                if item["category"]!=category:continue
                oid=int(item["node_id"])
                mask=data[str(oid)]
                pad=int(math.ceil(NEAR_METRES/self.sem_res))+2
                distance=distance_transform_edt(~np.pad(mask,pad))*self.sem_res
                lower=(np.array(item["origin_xz"])-pad)*self.sem_res
                extent=(np.asarray(distance.shape[::-1])-1)*self.sem_res
                ids=np.asarray(self.tree.query_ball_point(lower+extent/2,np.linalg.norm(extent)/2+self.sem_res),int)
                points=self.points[ids]
                uv=np.rint((points[:,[0,2]]-lower)/self.sem_res).astype(int)
                inside=(uv>=0).all(axis=1)&(uv<distance.shape[::-1]).all(axis=1)
                inside&=(points[:,1]<=item["max_y"]+.3)&(points[:,1]>=item["min_y"]-2.1)
                ids=ids[inside];uv=uv[inside]
                dist=distance[uv[:,1],uv[:,0]]
                ids=ids[(dist>0)&(dist<=NEAR_METRES)]
                ids=np.asarray([i for i in ids if self.can_approach(i)],int)
                if not len(ids):continue
                values=[]
                for start in range(0,len(ids),512):
                    src=self.points[ids[start:start+512]].copy();src[:,1]+=eyes
                    quality,_=self.rays.measure(src,oid,hfov=hfov,vfov=vfov)
                    values.extend(quality)
                values=np.asarray(values)
                for i,q in zip(ids[values>=max(4/48,.65*values.max())],values[values>=max(4/48,.65*values.max())]):
                    if i not in selected or q>selected[i][0]:selected[i]=(q,oid)
        keys=sorted(selected)
        pts=self.points[np.asarray(keys,int)].astype("f4")
        owners=np.array([selected[k][1] for k in keys],int)
        islands=np.array([self.pf.get_island(p) for p in pts],int)
        return pts,owners,islands

    def goals(self,category):
        if category not in self.atlas:
            path=self.cache/(category.replace("/","_")+".npz")
            if path.exists():
                with np.load(path) as z:pts,owners,islands=(z[k] for k in ("pts","owners","islands"))
            else:
                pts,owners,islands=self.build(category)
                tmp=path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,pts=pts,owners=owners,islands=islands);tmp.replace(path)
            # Several upward-facing triangles can share horizontal coordinates on different floors.
            rc=np.floor((pts[:,[0,2]]-self.origin)/self.res).astype(int)
            by_cell={}
            for i,k in enumerate(rc):by_cell.setdefault(tuple(k),[]).append(i)
            self.atlas[category]=(pts,owners,islands,by_cell)
        return self.atlas[category]
