"""Replay frozen independent policies. Geometry is used only to illustrate the measured trials."""
import gzip
import hashlib
import json
import sys
import os
from pathlib import Path
import numpy as np
import cv2
import habitat
from habitat.config import read_write
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from habitat_sim.utils.common import quat_to_coeffs
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

E = Path(os.environ["E"])
OLD = E / "mp3d-objectnav-transfer-v1"
sys.path[:0] = [str(E/"visibility-endpoint-v1"), str(OLD)]
HERE = Path(__file__).resolve().parent
METHODS = ["habitat_snap","ok_robot","mt_eqa","partnr","ours"]


def prepare(dataset, scene, ident):
    opts = ["habitat.environment.iterator_options.shuffle=false",
            "habitat.simulator.habitat_sim_v0.gpu_device_id="+os.environ["VIS_GPU"]]
    if dataset == "hssd":
        from evaluate import load_input
        import mesh_views
        ds,config,maps,src = load_input("val",scene,{ident})
        opts += ["habitat.simulator.scene_dataset="+str(config),
                 "habitat.simulator.navmesh_include_static_objects=true"]
        config_name = "hssd-200_objectnav_hssd-hab"
        geometry = {}
        constructor = mesh_views.TriangleMesh
        def capture(scene_obj, vertices, faces):
            geometry.update(vertices=vertices, faces=faces)
            return constructor(scene_obj, vertices, faces)
        mesh_views.TriangleMesh = capture
        try:
            rays = mesh_views.SceneRays(src/"assembled/scenes"/(scene+".glb"),
                    src/"habitat/scenes"/(scene+".scene_instance.json"),maps/(scene+".json"))
        finally:
            mesh_views.TriangleMesh = constructor
        v,f,owners,colors = geometry["vertices"],geometry["faces"],rays.owners,None
    else:
        from geometry import F, load_geometry, rays as scene_rays
        ds = ObjectNavDatasetV1()
        with gzip.open(OLD/"data/val/content"/(scene+".json.gz"),"rt") as source:
            ds.from_json(source.read())
        for item in ds.episodes:
            item.scene_id = F["meshes"][scene]
        config_name = "objectnav_mp3d"
        rays = scene_rays(scene)
        v,f,owners,*_ = load_geometry(scene)
        ply = Path(F["meshes"][scene]).with_name(scene+"_semantic.ply")
        with ply.open("rb") as s:
            header = []
            while not header or header[-1]!="end_header":
                header.append(s.readline().decode().strip())
            offset = s.tell()
        n = int(next(h for h in header if h.startswith("element vertex ")).split()[-1])
        colors = np.memmap(ply, dtype=[("v","<f4",3),("rgb","u1",3)],mode="r",offset=offset,shape=(n,))["rgb"]
    ds.episodes = [next(ep for ep in ds.episodes if ep.episode_id==ident)]
    cfg = habitat.get_config("benchmark/nav/objectnav/"+config_name+".yaml",overrides=opts)
    with read_write(cfg):
        sensors = cfg.habitat.simulator.agents.main_agent.sim_sensors
        cfg.habitat.simulator.agents.main_agent.sim_sensors={"rgb_sensor":sensors.rgb_sensor}
    return ds,cfg,rays,v,f,owners,colors


def mask(rays, cam, hfov, shape, oid):
    h,w=shape
    yy,xx=np.indices((h,w))
    focal=w/(2*np.tan(np.deg2rad(hfov)/2))
    local=np.stack([(xx+.5-w/2)/focal,-(yy+.5-h/2)/focal,-np.ones_like(xx)],-1).reshape(-1,3)
    directions=np.ascontiguousarray(Rotation.from_quat(quat_to_coeffs(cam.rotation)).apply(local),dtype="f4")
    origins=np.ascontiguousarray(np.broadcast_to(cam.position,directions.shape),dtype="f4")
    face=rays.scene.run(origins,directions,output=1)["primID"]
    return ((face>=0)&(rays.owners[np.maximum(face,0)]==oid)).reshape(h,w)


def main(dataset,scene,ident,protocol="independent"):
    shared=protocol=="shared"
    out=HERE/("shared" if shared else "data")/(dataset+"-"+scene+"-"+ident)
    out.mkdir(parents=True,exist_ok=True)
    ds,cfg,rays,v,faces,owners,colors=prepare(dataset,scene,ident)
    ep=ds.episodes[0]
    doc=dict(dataset=dataset,scene=scene,episode=ident,category=ep.object_category,protocol=protocol,methods={})
    folders={}
    if shared:
        groups=[("category-all-standpoints-v1/fast",["mapg","ok_robot","bim","partnr_shared","ours"]),
                ("category-all-standpoints-v1/view",["mt_eqa_224"]),("pool-planner-cross-v1/route",["hov"])]
        for folder,keys in groups:
            source=E/folder/"episodes"/dataset/scene/(ident+".json.gz")
            pool=json.loads(gzip.decompress(source.read_bytes()))
            digest=pool.get("digest",pool.get("candidate_digest"))
            assert digest and digest==doc.setdefault("candidate_digest",digest)
            for key in keys:
                folders[key]=(source,pool["methods"][key])
    start_sha=None
    with habitat.Env(config=cfg,dataset=ds) as env:
        for method in (list(folders) if shared else METHODS):
            if shared:
                source,trace=folders[method]
                oid=trace["plans"][-1]["object_id"] if trace["plans"] else -1
            elif method=="ours":
                region="mp3d-multifloor-v1" if dataset=="mp3d" else "hssd-surface-transfer-v1"
                source=E/region/"runs"/scene/(ident+".json")
                trace=json.loads(source.read_bytes())
                oid=trace["plans"][-1]["object_id"]
            else:
                source=E/"independent-category-nav-v1"/"episodes"/method/dataset/scene/(ident+".json.gz")
                trace=json.loads(gzip.decompress(source.read_bytes()))
                oid=trace["goal"]["oid"]
            env.current_episode=ep
            env.seed(int(hashlib.sha256((scene+"/"+ident).encode()).hexdigest()[:8],16)%(2**31-1))
            obs=env.reset()
            hash0=hashlib.sha256(np.ascontiguousarray(obs["rgb"]).tobytes()).hexdigest()
            if start_sha is None: start_sha=hash0
            assert start_sha==hash0
            positions=[env.sim.get_agent_state().position.tolist()]
            for action in trace["actions"]:
                obs=env.step(action)
                positions.append(env.sim.get_agent_state().position.tolist())
            delta=float(np.max(np.linalg.norm(np.asarray(positions)-trace["positions"],axis=1)))
            result=env.get_metrics()
            success=int(result["success"])
            length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
            assert delta<.001 and success==trace["success"] and abs(result["spl"]-trace["spl"])<1e-5
            assert abs(length-trace["length_m"])<.001 and abs(result["distance_to_goal"]-trace["final"])<.001
            assert env.episode_over
            im=np.ascontiguousarray(obs["rgb"][:,:,:3])
            cam=env.sim.get_agent_state().sensor_states["rgb"]
            target=(mask(rays,cam,cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.hfov,im.shape[:2],oid)
                    if oid>=0 else np.zeros(im.shape[:2],dtype=bool))
            assert cv2.imwrite(str(out/(method+".jpg")),im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95])
            assert cv2.imwrite(str(out/(method+"-mask.png")),255*target.astype("u1"))
            doc["methods"][method]=dict(oid=oid,positions=positions,length=length,spl=float(result["spl"]),
                success=success,distance=float(result["distance_to_goal"]),reason=trace.get("reason",trace.get("stop")),
                did_stop=trace["actions"][-1] in (0,"stop"),pixels=int(target.sum()),pose_error_m=delta,
                start_sha256=hash0,trace_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            print(dataset,scene,ident,method,success,length,delta,flush=True)
    routes=np.concatenate([r["positions"] for r in doc["methods"].values()])
    tree=cKDTree(routes[:,[0,2]])
    keep=[]
    for start in range(0,len(faces),150000):
        idx=faces[start:start+150000]
        centers=v[idx].mean(axis=1)
        distance,nearest=tree.query(centers[:,[0,2]])
        height=centers[:,1]-routes[nearest,1]
        keep.append((distance<3.1)&(height>=-.45)&(height<=1.65))
    keep=np.concatenate(keep)
    idx=faces[keep]
    ids, inverse=np.unique(idx,return_inverse=True)
    local_faces=inverse.reshape(-1,3).astype("i4")
    points=v[ids].astype("f4")
    if colors is None:
        # Shape shading only. Textures are shown in the Habitat RGB row.
        tri=points[local_faces]
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        norm=np.linalg.norm(normal,axis=1,keepdims=True)
        normal=normal/np.maximum(norm,1e-8)
        light=np.abs(normal@np.asarray([.34,.82,.46]))
        shade=np.zeros(len(points))
        count=np.zeros(len(points))
        for k in range(3):
            np.add.at(shade,local_faces[:,k],light)
            np.add.at(count,local_faces[:,k],1)
        vertex_colors=((.59+.41*(shade/count))[:,None]*[212,213,206]).astype("u1")
    else:
        vertex_colors=colors[ids]
    np.savez_compressed(out/"cutaway.npz",verts=points,faces=local_faces,colors=vertex_colors,
                        owners=owners[keep].astype("i4"))
    (out/"verified.json").write_text(json.dumps(doc,allow_nan=False))


if __name__=="__main__":
    main(*sys.argv[1:])
