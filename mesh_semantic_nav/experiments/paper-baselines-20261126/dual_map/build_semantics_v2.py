"""Extract ObjectNav footprints from the source GLB and public instance catalogue (no episodes)."""
import argparse
import collections
import csv
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

CATEGORIES = {"chair","toilet","bed","potted_plant","couch","tv"}
RESOLUTION = 0.025


def extract(release, scene, out):
    with (release/"habitat/semantics/objects.csv").open(encoding="utf8") as f:
        catalogue = {row["id"]:row["main_category"] for row in csv.DictReader(f)}
    scene_data = json.loads((release/"habitat/scenes"/(scene+".scene_instance.json")).read_bytes())
    placements=collections.defaultdict(list)
    for obj in scene_data["object_instances"]:
        placements[obj["template_name"]].append(obj["translation"])
    path=release/"assembled/scenes"/(scene+".glb")
    with path.open("rb") as f:
        magic,version,length,jlen,kind=struct.unpack("<4sIII4s",f.read(20))
        assert magic==b"glTF" and version==2 and length==path.stat().st_size and kind==b"JSON"
        doc=json.loads(f.read(jlen)); _,btype=struct.unpack("<I4s",f.read(8))
        assert btype==b"BIN\0"
        offset=f.tell()
    buf=np.memmap(str(path),dtype=np.uint8,mode="r")
    def array(index):
        a=doc["accessors"][index];v=doc["bufferViews"][a["bufferView"]]
        typ=np.dtype({5126:"<f4",5125:"<u4",5123:"<u2",5121:"u1"}[a["componentType"]])
        channels={"SCALAR":1,"VEC3":3}[a["type"]]
        start=offset+v.get("byteOffset",0)+a.get("byteOffset",0)
        return np.ndarray((a["count"],channels),dtype=typ,buffer=buf,offset=start,
                          strides=(v.get("byteStride",channels*typ.itemsize),typ.itemsize))
    items={}; meshes=collections.defaultdict(list); anchors={}
    def walk(idx,parent,owner):
        node=doc["nodes"][idx]
        if "matrix" in node:m=np.asarray(node["matrix"],float).reshape(4,4).T
        else:
            m=np.eye(4);m[:3,:3]=Rotation.from_quat(node.get("rotation",[0,0,0,1])).as_matrix()@np.diag(node.get("scale",[1,1,1]))
            m[:3,3]=node.get("translation",[0,0,0])
        world=parent@m
        if "fp_asset" in node.get("extras",{}):
            asset=node["extras"]["fp_asset"]; owner=None
            if catalogue.get(asset) in CATEGORIES and asset in placements:
                owner=idx
                items[idx]=dict(node_id=idx,template=asset,category=catalogue[asset])
                anchors[idx]=world[:3,3].copy()
        if owner is not None and "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode",4)!=4:continue
                v=array(prim["attributes"]["POSITION"])@world[:3,:3].T+world[:3,3]
                ix=array(prim["indices"]).reshape(-1) if "indices" in prim else np.arange(len(v))
                meshes[owner].append((v,ix.reshape(-1,3)))
        for child in node.get("children",[]):walk(child,world,owner)
    for root in doc["scenes"][doc.get("scene",0)]["nodes"]:walk(root,np.eye(4),None)
    # A merged file can contain extra objects omitted from the native Habitat layout;
    # repeated placements may also share exactly the same pose. Match one to one.
    by_asset=collections.defaultdict(list)
    for idx,record in items.items():
        by_asset[record["template"]].append(idx)
    matched={}; skipped=[]
    for asset,indices in by_asset.items():
        expected=np.asarray(placements[asset])
        candidates=np.asarray([anchors[i] for i in indices])
        distance=np.linalg.norm(expected[:,None,:]-candidates[None,:,:],axis=2)
        left,right=linear_sum_assignment(distance)
        if len(left)!=len(expected) or np.any(distance[left,right]>0.015):
            raise ValueError((scene,asset,"layout placement lacks nearby source mesh"))
        for i,j in zip(left,right):
            idx=indices[j]
            matched[idx]=dict(**items[idx],placement=int(i),alignment_m=float(distance[i,j]))
        skipped.extend(indices[j] for j in range(len(indices)) if j not in set(right.tolist()))
    out.mkdir(exist_ok=True,parents=True); data={}; rows=[]
    for idx,record in sorted(matched.items()):
        parts=meshes[idx]
        if not parts:raise ValueError((scene,idx,"no mesh"))
        lo=np.min([v.min(axis=0) for v,ix in parts],axis=0)
        hi=np.max([v.max(axis=0) for v,ix in parts],axis=0)
        origin=np.floor(lo[[0,2]]/RESOLUTION).astype(int)-1
        size=np.ceil(hi[[0,2]]/RESOLUTION).astype(int)-origin+2
        mask=np.zeros(tuple(size[::-1]),np.uint8)
        for vertices,indices in parts:
            # OpenCV's fixed-point rasterizer preserves subcell vertex locations.
            xy=np.rint((vertices[:,[0,2]]/RESOLUTION-origin)*256).astype(np.int32)
            for triangle in xy[indices]:
                cv2.fillConvexPoly(mask,triangle,1,shift=8)
        data[str(idx)]=mask.astype(bool)
        rows.append(dict(**record,origin_xz=origin.tolist(),min_y=lo[1],max_y=hi[1]))
    observed=collections.Counter(x["category"] for x in rows)
    expected=collections.Counter(catalogue.get(x["template_name"]) for x in scene_data["object_instances"] if catalogue.get(x["template_name"]) in CATEGORIES)
    if observed!=expected or len({(x["template"],x["placement"]) for x in rows})!=len(rows):
        raise ValueError(("missing or ambiguous target-mesh correspondence",observed,expected))
    np.savez_compressed(out/(scene+".npz"),**data)
    (out/(scene+".json")).write_text(json.dumps(dict(scene=scene,resolution=RESOLUTION,entities=rows,counts=observed,source_only_nodes=sorted(skipped)),separators=(",",":")))
    print(scene,dict(observed),len(rows),"entities checked against layout",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("hssd",type=Path);p.add_argument("scene");p.add_argument("out",type=Path)
    args=p.parse_args();extract(args.hssd,args.scene,args.out)
