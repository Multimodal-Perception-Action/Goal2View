"""Render two registered before/after RGB-D pairs from the unmodified HSSD scene geometry on CPU."""
import argparse
import csv
import hashlib
import io
import json
import mmap
import struct
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

WIDTH, HEIGHT, MAX_DEPTH = 160, 120, 5.0
K = np.array([[WIDTH/2, 0, (WIDTH-1)/2], [0, WIDTH/2, (HEIGHT-1)/2], [0, 0, 1.0]])
rows, cols = np.indices((HEIGHT, WIDTH))
CAMERA_RAYS = np.stack(((cols-K[0,2])/K[0,0], (rows-K[1,2])/K[1,1], np.ones_like(cols)), axis=-1)


class Mesh:
    def __init__(self, path, categories):
        self.file = path.open("rb")
        self.mapping = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, size, doc_size, kind = struct.unpack_from("<4sIII4s", self.mapping)
        assert (magic, version, size, kind) == (b"glTF", 2, len(self.mapping), b"JSON")
        self.doc = json.loads(self.mapping[20:20+doc_size])
        self.binary = 28+doc_size
        self.instances, self.parts, self.images = {}, [], {}
        def walk(i, mat, owner=-1):
            node = self.doc["nodes"][i]
            if any(key in node for key in ("translation","rotation","scale")):
                raise ValueError("Unexpected TRS: this renderer supports matrices used in the frozen GLBs")
            if "matrix" in node:
                mat = mat @ np.array(node["matrix"]).reshape(4,4).T
            info = node.get("extras",{})
            if "fp_asset" in info:
                owner = i
                key=info["fp_asset"]
                self.instances[owner] = dict(model=key, name=info.get("fp_name"), category=categories.get(key,""))
            if "mesh" in node:
                for prim in self.doc["meshes"][node["mesh"]]["primitives"]:
                    if prim.get("mode",4) == 1:
                        continue  # GL_LINES are zero-area guide lines and have no ray-occluding surface.
                    if prim.get("mode",4) != 4:
                        raise ValueError("Unsupported primitive")
                    acc=self.doc["accessors"][prim["attributes"]["POSITION"]]
                    corners = np.array(np.meshgrid(*zip(acc["min"],acc["max"]))).reshape(3,-1).T
                    xyz = corners @ mat[:3,:3].T + mat[:3,3]
                    self.parts.append((xyz.min(0),xyz.max(0),owner,mat,prim))
            for child in node.get("children",[]): walk(child,mat,owner)
        for i in self.doc["scenes"][self.doc.get("scene",0)]["nodes"]:
            walk(i,np.eye(4))

    def array(self,index):
        a=self.doc["accessors"][index]; v=self.doc["bufferViews"][a["bufferView"]]
        dt=np.dtype({5120:"i1",5121:"u1",5122:"<i2",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]])
        dims={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}[a["type"]]
        offset=self.binary+v.get("byteOffset",0)+a.get("byteOffset",0)
        arr=np.ndarray((a["count"],dims),dtype=dt,buffer=self.mapping,offset=offset,strides=(v.get("byteStride",dt.itemsize*dims),dt.itemsize))
        return arr.astype(float)/np.iinfo(dt).max if a.get("normalized",False) and dt.kind in ("u","i") else arr

    def image(self,index):
        if index not in self.images:
            view=self.doc["bufferViews"][self.doc["images"][index]["bufferView"]]
            off=self.binary+view.get("byteOffset",0)
            b=self.mapping[off:off+view["byteLength"]]
            self.images[index]=np.array(Image.open(io.BytesIO(b)).convert("RGB"))
        return self.images[index]

    def raycaster(self,cam,skip=None):
        scene=o3d.t.geometry.RaycastingScene(nthreads=2);lookup=[]
        extent=MAX_DEPTH*np.sqrt(1+1+(HEIGHT/WIDTH)**2)+0.2
        for lower,upper,owner,mat,pr in self.parts:
            if owner==skip or np.any(lower>cam+extent) or np.any(upper<cam-extent): continue
            vertices=self.array(pr["attributes"]["POSITION"])@mat[:3,:3].T+mat[:3,3]
            faces=self.array(pr["indices"]).reshape(-1,3)
            geom=scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices,dtype=np.float32)),o3d.core.Tensor(np.ascontiguousarray(faces,dtype=np.uint32)))
            assert geom==len(lookup)
            lookup.append((owner,pr))
        return scene,lookup

    def render(self,rc,pose,include_rgb):
        scene,lookup=rc
        dirs=CAMERA_RAYS@pose[:3,:3].T
        rays=np.concatenate((np.broadcast_to(pose[:3,3],dirs.shape),dirs),axis=-1).astype(np.float32)
        hit=scene.cast_rays(o3d.core.Tensor(rays),nthreads=2)
        dep=hit["t_hit"].numpy()
        mask=np.isfinite(dep)&(dep>.15)&(dep<MAX_DEPTH)
        ids=np.full(mask.shape,-1,np.int32)
        geom=hit["geometry_ids"].numpy(); faces=hit["primitive_ids"].numpy(); bary=hit["primitive_uvs"].numpy()
        rgb=np.zeros((*mask.shape,3),np.uint8)
        for gid in np.unique(geom[mask]):
            who,pr=lookup[gid];sl=mask&(geom==gid);ids[sl]=who
            if not include_rgb:continue
            material=self.doc["materials"][pr["material"]].get("pbrMetallicRoughness",{})
            factor=np.asarray(material.get("baseColorFactor",[1.,1.,1.,1.]))[:3]
            channels=np.ones((sl.sum(),3))*factor
            tex=material.get("baseColorTexture")
            if tex:
                transform=tex.get("extensions",{}).get("KHR_texture_transform",{})
                uv_key="TEXCOORD_"+str(transform.get("texCoord",tex.get("texCoord",0)))
                if uv_key in pr["attributes"]:
                    tx=self.doc["textures"][tex["index"]]; img=self.image(tx["source"])
                    tri=self.array(pr["indices"]).reshape(-1,3)[faces[sl]]
                    uv0=self.array(pr["attributes"][uv_key])[tri]
                    ab=bary[sl]; w=np.column_stack((1-ab.sum(1),ab))
                    uv=(uv0*w[:,:,None]).sum(1)*transform.get("scale",[1,1])
                    theta=transform.get("rotation",0.0)
                    if theta:
                        ct,st=np.cos(theta),np.sin(theta)
                        uv=uv@np.array([[ct,st],[-st,ct]])
                    uv+=transform.get("offset",[0,0])
                    sampler=self.doc.get("samplers",[])[tx["sampler"]] if "sampler" in tx else {}
                    for k,key in enumerate(("wrapS","wrapT")):
                        wrap=sampler.get(key,10497)
                        if wrap==10497:uv[:,k]%=1.
                        elif wrap==33648:uv[:,k]=1-np.abs((uv[:,k]%2)-1)
                        elif wrap==33071:uv[:,k]=np.clip(uv[:,k],0.,1.)
                        else:raise ValueError(wrap)
                    wh=np.array([img.shape[1],img.shape[0]])
                    xy=np.minimum((uv*wh).astype(int),wh-1)
                    channels*=img[xy[:,1],xy[:,0]]/255.
            rgb[sl]=np.rint(255*np.clip(channels,0,1)).astype(np.uint8)
        return rgb,np.where(mask,dep,0).astype(np.float32),ids


def pose_at(ep,turn):
    quat=np.asarray(ep["start_rotation"]); x,y,z,w=quat
    # Official rotations are Habitat y-up. Rotate canonical -Z view around global +Y.
    forward=np.array([-2*(x*z+w*y),0, -(1-2*(x*x+y*y))]); forward/=np.linalg.norm(forward)
    theta=turn*np.pi/2; c,s=np.cos(theta),np.sin(theta);forward=forward@np.array([[c,0,-s],[0,1,0],[s,0,c]])
    down=np.array([0.,-1.,0.]); right=np.cross(down,forward)
    out=np.eye(4);out[:3,:3]=np.column_stack((right,down,forward));out[:3,3]=np.array(ep["start_position"])+[0,1.1,0]
    return out


def run(release,frozen,output):
    categories={r["id"]:r["main_category"] for r in csv.DictReader((release/"hssd/habitat/semantics/objects.csv").open(encoding="utf8"))}
    tasks={r["key"]:r for r in map(json.loads,(frozen/"policy-inputs.jsonl").read_text().splitlines())}
    ids=(frozen/"smoke-ids.txt").read_text().splitlines()
    scenes=json.loads((frozen/"freeze.json").read_bytes())["smoke_scenes"]
    output.mkdir(exist_ok=True,parents=True)
    for sid in scenes:
        mesh=Mesh(release/"hssd/assembled/scenes"/(sid+".glb"),categories)
        choices=[]; examined=[]
        for eid in (key for key in ids if tasks[key]["scene"]==sid):
            ep=tasks[eid];rc=mesh.raycaster(pose_at(ep,0)[:3,3])
            for turn in range(4):
                pose=pose_at(ep,turn);_,_,owner=mesh.render(rc,pose,False)
                who,counts=np.unique(owner,return_counts=True)
                chairs=[(int(n),int(i)) for i,n in zip(who,counts) if mesh.instances.get(i,{}).get("category")=="chair" and n>=64]
                examined.append((eid,turn,len(chairs)))
                if chairs:
                    count,which=sorted(chairs,key=lambda v:(-v[0],v[1]))[0]
                    choices.append((eid,turn,which,count));break
            if choices:break
        if not choices:raise ValueError(f"No qualifying visible chair across the six frozen starts of {sid}")
        eid,turn,which,count=choices[0];folder=output/sid;folder.mkdir(exist_ok=True)
        before,old_depth,old_owner=mesh.render(rc,pose,True);del rc
        after,new_depth,new_owner=mesh.render(mesh.raycaster(pose[:3,3],skip=which),pose,True)
        target=old_owner==which
        changed_depth=np.abs(new_depth-old_depth)>.02
        assert target.sum()==count and not (changed_depth&~target).any()
        observation_file=folder/"observations.npz"
        np.savez_compressed(observation_file,K=K,pose=pose,before_rgb=before,before_depth=old_depth,after_rgb=after,after_depth=new_depth)
        truth_file=folder/"scorer-only.npz";np.savez_compressed(truth_file,source_chair_pixels=target)
        Image.fromarray(np.hstack((before,after))).save(folder/"before-after.jpg",quality=90)
        evidence={"scene":sid,"source_glb":sid+".glb","episode_key":eid,"turn_quarter":turn,
                  "test":"remove single visible chair","sensor":"CPU unlit material base color RGB and optical-axis depth in metres, registered OpenCV pose",
                  "width":WIDTH,"height":HEIGHT,"depth_range_m":[.15,MAX_DEPTH],"height_over_episode_origin_m":1.1,
                  "instance_node":which,"object":mesh.instances[which],"visible_pixels":count,
                  "changed_depth_pixels":int(changed_depth.sum()),"view_search":examined,
                  "observations_sha256":hashlib.sha256(observation_file.read_bytes()).hexdigest(),
                  "scorer_only_sha256":hashlib.sha256(truth_file.read_bytes()).hexdigest()}
        (folder/"event.json").write_text(json.dumps(evidence,indent=2))
        print("rendered",sid,eid,count,int(changed_depth.sum()),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for key in ("release","frozen","output"):ap.add_argument(key,type=Path)
    args=ap.parse_args();run(args.release,args.frozen,args.output)
