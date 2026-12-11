"""Prepare DovSG recorder inputs or run the published map-only instance/graph update."""
import argparse
import ast
import hashlib
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def frame(path):
    with np.load(path,allow_pickle=False) as f:
        rgb,depth,K,pose=(f[k] for k in ("rgb","depth","K","pose"))
    row,col=np.indices(depth.shape)
    point=np.stack(((col-K[0,2])*depth/K[0,0],(row-K[1,2])*depth/K[1,1],depth),axis=-1).astype(np.float32)
    return dict(rgb=rgb.astype(np.float32)/255.,point=point,mask=depth>0,depth=depth,pose=pose,intrinsic=K)


def records(scene):
    manifest=json.loads((scene/"manifest.json").read_bytes())
    records={}
    for row in manifest["frames"]:
        if "path" not in row: continue
        path=scene/row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row["sha256"]:raise ValueError(f"Changed frame: {path}")
        records.setdefault(row["phase"],[]).append(path)
    if len(records["initial"])<3 or min(len(records[k]) for k in ("removed","unchanged"))<2:
        raise ValueError("Insufficient distinct camera observations for upstream association")
    return records


def prepare(frames,folder):
    for name in ("rgb","point","mask","depth","poses"):
        (folder/name).mkdir(parents=True,exist_ok=True)
    for i,path in enumerate(frames):
        obs=frame(path); name=f"{i:06d}"
        Image.fromarray(np.rint(obs["rgb"]*255).astype(np.uint8)).save(folder/"rgb"/(name+".jpg"),quality=100,subsampling=0)
        for k in ("point","mask","depth"): np.save(folder/k/(name+".npy"),obs[k])
        np.savetxt(folder/"poses"/(name+".txt"),obs["pose"])
    h,w=obs["depth"].shape
    (folder/"metadata.json").write_text(json.dumps(dict(h=h,w=w,K=obs["intrinsic"].tolist(),dist_coef=[0]*5,length=len(frames))))


def controller(source):
    import torch
    from tqdm import tqdm
    from dovsg.memory.instances.instance_process import InstanceProcess
    from dovsg.memory.scene_graph.scene_graph_processer import SceneGraphProcesser
    from dovsg.scripts.rgb_feature_match import RGBFeatureMatch
    # Use the authors' unmodified controller methods. The class initializer opens
    # a hardware socket; this mapping-only invocation prepares its file-backed state.
    code=(source/"dovsg/controller.py").read_bytes()
    if hashlib.sha256(code).hexdigest()!="2900449a88a77f2306cda6d4947fe727e8e6d2b2d2d01de0b29c2335042fa3e6":raise ValueError("Unexpected source")
    cls=next(n for n in ast.parse(code).body if getattr(n,"name",None)=="Controller")
    names=("create_memory_floder","get_view_dataset","get_semantic_memory","get_instances","get_instance_scene_graph",
           "get_lightglue_features","update_scene","find_need_to_delete_indexes","project_point_to_pixel",
           "update_instance_objects","update_view_dataset","update_scene_graph","save_step_memroy")
    methods=[n for n in cls.body if getattr(n,"name",None) in names]
    assert len(methods)==len(names)
    ns=dict(np=np,cv2=cv2,torch=torch,pickle=pickle,json=json,tqdm=tqdm,InstanceProcess=InstanceProcess,
            SceneGraphProcesser=SceneGraphProcesser,RGBFeatureMatch=RGBFeatureMatch)
    exec(compile(ast.Module(body=methods,type_ignores=[]),str(source/"dovsg/controller.py"),"exec"),ns)
    return type("MapOnlyController",(),{k:ns[k] for k in names})


def state(out,recorder,cls):
    obj=cls()
    obj._memory_dir=out
    obj.recorder_dir=recorder
    obj.step=0; obj.interval=1; obj.resolution=.01; obj.nb_neighbors=35; obj.std_ratio=1.5
    obj.box_threshold=.2; obj.text_threshold=.2; obj.nms_threshold=.5; obj.delete_rate=.5
    obj.classes_and_colors=None; obj.lightglue_features=None; obj.part_level_classes=["handle"]; obj.save_memory=True
    obj.delete_object_bias=False
    obj.create_memory_floder()
    return obj


def summarize(obj):
    return dict(classes=[str(n.node_class) for n in obj.instance_scene_graph.object_nodes.values()],
                instance_count=len(obj.instance_objects),voxel_count=len(obj.view_dataset.indexes_colors_mapping_dict),
                graph_edges=[(str(n.parent.node_id),str(n.parent_relation),str(n.node_id)) for n in obj.instance_scene_graph.object_nodes.values() if n.parent is not None])


def match_previous_chair(obj,reference):
    candidates=[]
    for inst in obj.instance_objects:
        keys,counts=np.unique(inst["class_name"],return_counts=True)
        category=str(keys[counts.argmax()])
        if "chair" not in category.lower(): continue
        vox=set(inst["indexes"])
        candidates.append(dict(category=category,iou=len(vox&reference)/len(vox|reference)))
    return max(candidates,key=lambda item:item["iou"],default={"category":None,"iou":0.})


def main(args):
    scene=args.scene.resolve(); out=args.out.resolve(); source=args.source.resolve()
    all_frames=records(scene); recorder=out/"recorder"
    prepare(all_frames["initial"],recorder)
    if args.prepare_only:
        print(f"{scene.name}: prepared {len(all_frames['initial'])} registered native initial frames, {len(all_frames['removed'])} paired updates")
        return
    def stage(name):
        fn=out/"native-stage.json"; tmp=fn.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(stage=name,updated=time.time())))
        os.replace(tmp,fn);print("stage",name,flush=True)
    stage("model_imports")
    sys.path.insert(0,str(source))
    import torch
    random.seed(999);np.random.seed(999);torch.manual_seed(999);torch.cuda.manual_seed(999)
    # Native model paths are relative to the author's working directory; verified
    # checkpoints must be exposed at ./checkpoints before calling the perception code.
    cls=controller(source)
    base=state(out/"initial",recorder,cls)
    stage("registered_memory");base.get_view_dataset()
    stage("initial_detection_and_clip");base.get_semantic_memory()
    stage("initial_instance_fusion");base.get_instances()
    stage("initial_graph");base.get_instance_scene_graph()
    stage("lightglue");base.get_lightglue_features()
    report={"initial":summarize(base)}
    if not base.instance_objects: raise RuntimeError("No independently perceived initial instances")
    import copy
    branches={}
    for phase in ("unchanged","removed"):
        stage(phase+"_observation_instance_and_graph_update")
        obj=copy.deepcopy(base); obj._memory_dir=out/phase
        obs={str(i):frame(path) for i,path in enumerate(all_frames[phase])}
        obj.update_scene(obs);report[phase]=summarize(obj)
        branches[phase]=obj
    stage("score_after_prediction")
    ref=set()
    for index,path in enumerate(all_frames["initial"]):
        with np.load(scene/"scorer-only"/("initial-"+path.stem+".npz")) as gt:
            mask=gt["previous_chair_pixels"]&base.view_dataset.pixel_index_masks[index]
        ref.update(base.view_dataset.pixel_index_mappings[index][mask].tolist())
    if not ref:raise ValueError("Empty scorer-only previous-chair support")
    matched={phase:match_previous_chair(obj,ref) for phase,obj in {"initial":base,**branches}.items()}
    threshold=.25
    report["scorer"]=dict(previous_source_voxels=len(ref),threshold_iou=threshold,best_chair=matched,
        pass_target=matched["initial"]["iou"]>=threshold and matched["unchanged"]["iou"]>=threshold and matched["removed"]["iou"]<threshold)
    (out/"semantic-result.json").write_text(json.dumps(report,indent=2))
    stage("finished")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for k in ("source","scene","out"): ap.add_argument(k,type=Path)
    ap.add_argument("--prepare-only",action="store_true")
    main(ap.parse_args())
