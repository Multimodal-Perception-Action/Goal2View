"""Build and query real ConceptGraphs and OVSG components on the same fixed HSSD views."""
import abc
import ast
import copy
import fcntl
import hashlib
import heapq
from abc import ABC,abstractmethod
from enum import Enum
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import sys
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from PIL import Image
import open_clip
from common import HERE,CATEGORIES,frames,scenes,save_footprints,backproject

WEIGHTS=Path("/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/checkpoints/laion2b_s32b_b79k.bin")
WORDS=[x.replace("_"," ") for x in CATEGORIES]
CG=HERE/"vendor/concept-graphs-93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph"
OV=HERE/"vendor/OVSG-842f3ead2df43e8ab5bd68fe24fcf595dfd19fed/ovsg/env/algo/notion.py"

def load_symbols(path,names,env):
    # Take complete, unmodified published definitions without optional training/GUI imports.
    tree=ast.parse(path.read_bytes())
    selected=[n for n in tree.body if getattr(n,"name",None) in names]
    assert {n.name for n in selected}==set(names)
    future=ast.parse("from __future__ import annotations").body[0]
    exec(compile(ast.Module(body=[future]+selected,type_ignores=[]),str(path),"exec"),env)

def cloud(points):
    result=o3d.geometry.PointCloud()
    result.points=o3d.utility.Vector3dVector(np.asarray(points,dtype=np.float64))
    return result

@lru_cache(None)
def encoder():
    if not torch.cuda.is_available():raise RuntimeError("visual feature encoder needs assigned accelerator")
    model,_,transform=open_clip.create_model_and_transforms("ViT-H-14",pretrained=str(WEIGHTS),device="cuda")
    model.eval()
    with torch.inference_mode():
        text=F.normalize(model.encode_text(open_clip.tokenize(WORDS).to("cuda")).float(),dim=-1).cpu().numpy()
    return model,transform,text

def observations(scene):
    base=HERE/"features";base.mkdir(exist_ok=True)
    file=base/(scene+".npz")
    with (base/(scene+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.exists():
            model,transform,text=encoder()
            crops=[]; identities=[]; indices=[]; pts=[]
            for index,frame in enumerate(frames(scene)):
                ids,counts=np.unique(frame["instance"][frame["depth"]>0],return_counts=True)
                for obj in ids[(ids>=0)&(counts>=64)]:
                    mask=(frame["instance"]==obj)&(frame["depth"]>.1)&(frame["depth"]<=6.)
                    y,x=np.nonzero(mask)
                    if len(y)<64:continue
                    points,_=backproject(frame,y,x)
                    world=np.asarray(cloud(points).voxel_down_sample(.025).points).astype("float32")
                    if len(world)<16:continue
                    crop=np.where(mask[:,:,None],frame["rgb"],np.uint8(127))[max(0,y.min()-2):y.max()+3,max(0,x.min()-2):x.max()+3]
                    crops.append(transform(Image.fromarray(crop))); pts.append(world)
                    indices.append(index);identities.append(int(obj))
            features=[]
            with torch.inference_mode():
                for i in range(0,len(crops),4):
                    batch=torch.stack(crops[i:i+4]).to("cuda")
                    features.extend(F.normalize(model.encode_image(batch).float(),dim=-1).cpu().numpy())
            offsets=np.cumsum([0]+[len(p) for p in pts])
            tmp=base/(scene+".tmp.npz")
            np.savez_compressed(tmp,feature=np.asarray(features).reshape(-1,1024),ids=identities,frame=indices,
                xyz=np.vstack(pts) if pts else np.empty((0,3)),offsets=offsets,text=text)
            tmp.replace(file)
    with np.load(file,allow_pickle=False) as f:return dict(f)

@lru_cache(None)
def concept_api():
    env=dict(np=np,torch=torch,F=F,o3d=o3d,copy=copy)
    for part,names in [
        ("utils/general_utils.py",["to_tensor","to_numpy"]),
        ("slam/slam_classes.py",["DetectionList","MapObjectList"]),
        ("utils/ious.py",["compute_iou_batch"]),
        ("slam/utils.py",["process_pcd","get_bounding_box","merge_obj2_into_obj1"]),
        ("slam/mapping.py",["compute_spatial_similarities","compute_visual_similarities","aggregate_similarities","merge_detections_to_objects"])]:
        load_symbols(CG/part,names,env)
    return SimpleNamespace(**env)

def conceptgraphs(scene,obs):
    api=concept_api()
    cfg=SimpleNamespace(device="cpu",spatial_sim_type="iou",match_method="sim_sum",phys_bias=0.,
                        downsample_voxel_size=.025,dbscan_remove_noise=False)
    objects=api.MapObjectList()
    for frame in np.unique(obs["frame"]):
        det=api.DetectionList()
        for j in np.flatnonzero(obs["frame"]==frame):
            points=obs["xyz"][obs["offsets"][j]:obs["offsets"][j+1]]
            pcd=cloud(points)
            feat=torch.from_numpy(obs["feature"][j])
            text=obs["text"][int(np.argmax(obs["text"]@obs["feature"][j]))]
            det.append(dict(pcd=pcd,bbox=api.get_bounding_box(cfg,pcd),clip_ft=feat,
                            text_ft=torch.from_numpy(text),num_detections=1,view=[int(frame)]))
        if not objects:objects.extend(det);continue
        sim=api.aggregate_similarities(cfg,api.compute_spatial_similarities(cfg,det,objects),api.compute_visual_similarities(cfg,det,objects))
        sim[sim<1.2]=-float("inf")
        objects=api.merge_detections_to_objects(cfg,det,objects,sim)
    groups=[]
    if objects:
        for name,feature in zip(CATEGORIES,obs["text"]):
            scores=objects.compute_similarities(torch.from_numpy(feature));j=int(scores.argmax())
            obj=objects[j]
            groups.append((name,np.asarray(obj["pcd"].points),dict(retrieved_instance=j,score=float(scores[j]),observations=obj["num_detections"])))
    save_footprints("conceptgraphs",scene,groups,.025,dict(objects=len(objects),detections=len(obs["ids"]),
        multiview=sum(o["num_detections"]>=2 for o in objects),input="anonymous frame masks, CLIP H/14, point clouds",variant="published pre-postprocessing object map, AABB IoU + sim_sum, threshold 1.2, cosine top1"))

@lru_cache(None)
def ovsg_api():
    env=dict(ABC=ABC,abstractmethod=abstractmethod,Enum=Enum,np=np,torch=torch,heapq=heapq,copy=copy,o3d=o3d)
    load_symbols(OV,["Space","Domain","FeatureType","Feature","Notion","NotionPcd","NotionGraph"],env)
    return SimpleNamespace(**env)

def ovsg(scene,obs):
    api=ovsg_api();graph=api.NotionGraph()
    for identity in np.unique(obs["ids"]):
        ids=np.flatnonzero(obs["ids"]==identity)
        xyz=np.vstack([obs["xyz"][obs["offsets"][j]:obs["offsets"][j+1]] for j in ids])
        points=cloud(xyz).voxel_down_sample(.025)
        keys=[api.Feature(obs["feature"][j],api.FeatureType.CLIPIMG) for j in ids]
        position=np.mean(np.asarray(points.points),axis=0)
        node=api.NotionPcd(position,api.Domain.INS,keys,points,[],[],"observed instance",api.Space.STATIC)
        graph.add_notion(keys,node,position,api.Domain.INS,"observed instance",api.Space.STATIC)
    groups=[]
    if not graph.empty():
        for name,feat in zip(CATEGORIES,obs["text"]):
            key=api.Feature(feat,api.FeatureType.CLIPTXT)
            ns,scores=graph.search_by_key([key],1,api.Domain.INS,api.Space.STATIC)
            groups.append((name,np.asarray(ns[0].content.points),dict(retrieved_instance=ns[0].id,score=float(scores[0]))))
    save_footprints("ovsg",scene,groups,.025,dict(objects=len(graph.notions),detections=len(obs["ids"]),
        input="anonymous consistent instances, observed surfaces and OpenCLIP H/14 keys",
        query="native NotionGraph.search_by_key, single category, no relation edges or language model"))

if __name__=="__main__":
    method,split=sys.argv[1:];fn={"conceptgraphs":conceptgraphs,"ovsg":ovsg}[method]
    torch.set_num_threads(2)
    for scene in scenes(split):
        if not (HERE/"maps"/method/(scene+".json")).exists():fn(scene,observations(scene))
