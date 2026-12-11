import csv
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from mesh_views import SceneRays, EmbreeScene, TriangleMesh


def build(source, scene, out, categories):
    """Decode HM3D semantic vertex colors in the source mesh, independent of episode annotations."""
    color_id, labels = {}, {}
    with (out/"category.tsv").open() as f:
        mapping = {r["raw_category"]:r["mpcat40"] for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}
    with (source/(scene+".semantic.txt")).open() as f:
        next(f)
        for instance, code, name, _ in csv.reader(f):
            i = int(instance)
            color_id[int(code, 16)] = i
            if mapping.get(name) in categories:
                labels[i] = mapping[name]
    with (source/(scene+".semantic.glb")).open("rb") as f:
        magic, version, _, size, kind = struct.unpack("<4sIII4s", f.read(20))
        assert (magic,version,kind) == (b"glTF",2,b"JSON")
        doc = json.loads(f.read(size))
        _, bin_type = struct.unpack("<I4s", f.read(8))
        assert bin_type == b"BIN\0"
        raw = f.read()
    def accessor(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype({5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]])
        channels = {"VEC3":3,"VEC4":4,"SCALAR":1}[a["type"]]
        return np.ndarray((a["count"],channels), dtype=dtype, buffer=raw,
                          offset=view.get("byteOffset",0)+a.get("byteOffset",0),
                          strides=(view.get("byteStride", channels*dtype.itemsize), dtype.itemsize))
    vertices, faces, owners = [], [], []
    vertex_base = 0
    for node in doc["nodes"]:
        assert not any(k in node for k in ("matrix","rotation","translation","scale","children"))
        for part in doc["meshes"][node["mesh"]]["primitives"]:
            assert part.get("mode",4) == 4
            v = accessor(part["attributes"]["POSITION"])
            faces_local = accessor(part["indices"]).astype(np.int32).reshape(-1,3)
            color = accessor(part["attributes"]["COLOR_0"])[:,:3]
            linear = color.astype(float)/np.iinfo(color.dtype).max
            srgb = np.where(linear<=.0031308, 12.92*linear, 1.055*linear**(1/2.4)-.055)
            codes = np.rint(srgb*255).astype(int) @ np.array([65536,256,1])
            unique, inverse = np.unique(codes,return_inverse=True)
            ids = np.array([color_id.get(int(c),-1) for c in unique],dtype=np.int32)[inverse][faces_local]
            own = np.where((ids[:,0]==ids[:,1]) & (ids[:,1]==ids[:,2]),ids[:,0],-1)
            # Official stage configuration maps source Z-up to Habitat Y-up.
            vertices.append(np.ascontiguousarray(v[:,[0,2,1]] * np.array([1,1,-1],dtype="f4")))
            faces.append(faces_local+vertex_base)
            owners.append(own)
            vertex_base += len(v)
    v, face, owner = np.concatenate(vertices), np.concatenate(faces), np.concatenate(owners)
    obj = SceneRays.__new__(SceneRays)
    obj.owners, obj.samples = owner, {}
    obj.scene = EmbreeScene()
    obj.geometry = TriangleMesh(obj.scene, v, face)
    maps = out / "maps"
    maps.mkdir(exist_ok=True)
    entities, masks = [], {}
    res = .025
    for i, category in labels.items():
        tri = v[face[owner==i]]
        if not len(tri):
            continue
        areas = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        cum = areas.cumsum(dtype=float)
        if cum[-1]<=0:
            continue
        picked = tri[np.searchsorted(cum,(np.arange(48)+.5)*cum[-1]/48)]
        u = np.sqrt((np.arange(48)*.61803398875+.31)%1)
        w = (np.arange(48)*.41421356237+.67)%1
        obj.samples[i] = (picked[:,0]*(1-u[:,None])+picked[:,1]*(u*(1-w))[:,None]+picked[:,2]*(u*w)[:,None]).astype("f4")
        xy = np.rint(tri[:,:,[0,2]]/res).astype("i4")
        lo, hi = xy.min((0,1)), xy.max((0,1))
        mask = np.zeros(tuple((hi-lo+1)[::-1]),np.uint8)
        for triangle in np.ascontiguousarray(xy-lo):
            cv2.fillConvexPoly(mask,triangle,1)
        masks[str(i)] = mask.astype(bool)
        entities.append(dict(node_id=i,category=category,origin_xz=lo.tolist(),
                             min_y=float(tri[:,:,1].min()),max_y=float(tri[:,:,1].max())))
    assert {e["category"] for e in entities} == set(categories)
    np.savez_compressed(maps/(scene+".npz"), **masks)
    (maps/(scene+".json")).write_text(json.dumps(dict(entities=entities,resolution=res)))
    audit = dict(entities=len(entities),faces=len(face),unassigned_faces=int((owner<0).sum()),
                 bounds=[v.min(0).tolist(),v.max(0).tolist()],labels="official raw_category to mpcat40")
    (maps/"geometry-audit.json").write_text(json.dumps(audit,indent=2))
    return maps,obj,np.asarray(audit["bounds"])
