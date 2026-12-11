"""First-hit visibility against the known scene triangles, without episode annotations."""
import json
import struct
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh


def transforms(doc):
    result = {}
    def visit(index, parent, owner):
        node = doc["nodes"][index]
        if "matrix" in node:
            local = np.asarray(node["matrix"]).reshape(4, 4).T
        else:
            local = np.eye(4)
            local[:3,:3] = Rotation.from_quat(node.get("rotation",[0,0,0,1])).as_matrix() @ np.diag(node.get("scale",[1,1,1]))
            local[:3,3] = node.get("translation",[0,0,0])
        world = parent @ local
        if "fp_asset" in node.get("extras",{}): owner = index
        result[index] = (world, owner)
        for child in node.get("children",[]): visit(child,world,owner)
    for index in doc["scenes"][doc.get("scene",0)]["nodes"]: visit(index,np.eye(4),None)
    return result


class SceneRays:
    def __init__(self, glb, layout, mapfile):
        with open(glb,"rb") as f:
            magic,version,length,jlen,kind = struct.unpack("<4sIII4s",f.read(20))
            assert magic==b"glTF" and version==2 and kind==b"JSON"
            doc=json.loads(f.read(jlen))
            assert struct.unpack("<I4s",f.read(8))[1]==b"BIN\0"
            base=f.tell()
        data=np.memmap(str(glb),mode="r",dtype=np.uint8)
        def array(index):
            a=doc["accessors"][index]; v=doc["bufferViews"][a["bufferView"]]
            typ=np.dtype({5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]])
            channels={"SCALAR":1,"VEC3":3}[a["type"]]
            return np.ndarray((a["count"],channels),dtype=typ,buffer=data,
                    offset=base+v.get("byteOffset",0)+a.get("byteOffset",0),
                    strides=(v.get("byteStride",channels*typ.itemsize),typ.itemsize))
        metadata=json.loads(Path(mapfile).read_bytes()); ids={r["node_id"] for r in metadata["entities"]}
        scene=json.loads(Path(layout).read_bytes()); placements=defaultdict(list)
        for item in scene["object_instances"]: placements[item["template_name"]].append(item["translation"])
        poses=transforms(doc); grouped=defaultdict(list)
        for i,(world,owner) in poses.items():
            if i==owner:grouped[doc["nodes"][i]["extras"]["fp_asset"]].append(i)
        skip=set()
        for asset,nodes in grouped.items():
            if asset not in placements:continue  # Keep static architecture.
            loc=np.array([poses[i][0][:3,3] for i in nodes])
            dist=np.linalg.norm(np.asarray(placements[asset])[:,None]-loc[None],axis=2)
            rows,cols=linear_sum_assignment(dist)
            keep={nodes[c] for r,c in zip(rows,cols) if dist[r,c]<=.015}
            skip.update(set(nodes)-keep)
        assert not(ids & skip)
        verts=[]; faces=[]; owners=[]; offset=0
        for i,(world,owner) in poses.items():
            node=doc["nodes"][i]
            if "mesh" not in node or owner in skip: continue
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode",4)!=4:continue
                v=np.asarray(array(prim["attributes"]["POSITION"])@world[:3,:3].T+world[:3,3],np.float32)
                idx=array(prim["indices"]).reshape(-1,3) if "indices" in prim else np.arange(len(v)).reshape(-1,3)
                faces.append(idx.astype(np.int32)+offset);verts.append(v);offset+=len(v)
                owners.append(np.full(len(idx),owner if owner in ids else -1,np.int32))
        v=np.concatenate(verts); f=np.concatenate(faces); self.owners=np.concatenate(owners)
        self.scene=EmbreeScene()
        self.geometry=TriangleMesh(self.scene,v,f)
        self.samples={}
        for i in sorted(ids):
            tri=v[f[self.owners==i]]
            area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
            cum=area.cumsum(dtype=float)
            if cum[-1]<=0:continue
            n=48
            picked=tri[np.searchsorted(cum,(np.arange(n)+.5)*cum[-1]/n)]
            u=np.sqrt((np.arange(n)*.61803398875+.31)%1)
            w=(np.arange(n)*.41421356237+.67)%1
            self.samples[i]=(picked[:,0]*(1-u[:,None])+picked[:,1]*(u*(1-w))[:,None]+picked[:,2]*(u*w)[:,None]).astype(np.float32)
        assert ids==set(self.samples)

    def measure(self,eyes,owner,yaw=None,hfov=np.pi/2,vfov=np.pi/2):
        # Horizontal camera. Estimate visible target surface using first hits, FOV and depth.
        eyes=np.atleast_2d(eyes).astype(np.float32)
        surface=self.samples[owner]
        dr=surface[None,:,:]-eyes[:,None,:]
        flat=np.linalg.norm(dr[:,:,[0,2]],axis=2)
        angles=np.arctan2(dr[:,:,2],dr[:,:,0])
        desired=np.arctan2(dr[:,:,2].mean(1),dr[:,:,0].mean(1))
        heading=desired if yaw is None else np.broadcast_to(yaw,len(eyes))
        da=(angles-heading[:,None]+np.pi)%(2*np.pi)-np.pi
        inside=(abs(da)<hfov/2) & (abs(np.arctan2(dr[:,:,1],np.maximum(flat*np.cos(da),1e-6)))<vfov/2)
        rays=np.ascontiguousarray(dr.reshape(-1,3))
        origins=np.ascontiguousarray(np.broadcast_to(eyes[:,None,:],dr.shape).reshape(-1,3))
        hits=self.scene.run(origins,rays,output=1)
        face=hits["primID"];t=hits["tfar"]
        direct=(face>=0)&(self.owners[np.maximum(face,0)]==owner)&(np.abs(t-1)*np.linalg.norm(rays,axis=1)<.075)
        return (inside&direct.reshape(inside.shape)).mean(1),desired
