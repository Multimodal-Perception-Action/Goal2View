"""Run the published DovSG geometric update functions on the stored shared RGB-D observations."""
import argparse
import ast
import copy
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import time

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from tqdm import tqdm

HASHES={
    "dovsg/utils/utils.py":"68239675fbc85ad00b420680787b815e911ba096cc8b5fdc313acaebb7b076a4",
    "dovsg/memory/view_dataset.py":"00f59f1e8a4d730d5d337cc96c1dec43dc3268562e706e430dfb0df64fe235df",
    "dovsg/controller.py":"2900449a88a77f2306cda6d4947fe727e8e6d2b2d2d01de0b29c2335042fa3e6",
}


def official_cpu_functions(source):
    ns=dict(globals())
    trees={}
    for filename,expected in HASHES.items():
        content=(source/filename).read_bytes()
        if hashlib.sha256(content).hexdigest()!=expected:raise ValueError("Source changed: "+filename)
        trees[filename]=ast.parse(content.decode("utf-8"))
    # Select only original CPU definitions. This avoids the robot-control, foundation-model and
    # GUI imports that the upstream controller executes at import time. No function body is edited.
    for fname,names in [("dovsg/utils/utils.py",["get_inlier_mask"]),
                        ("dovsg/memory/view_dataset.py",["Bounds","ViewDataset"])]:
        selected=[node for node in trees[fname].body if getattr(node,"name",None) in names]
        assert len(selected)==len(names)
        exec(compile(ast.Module(body=selected,type_ignores=[]),fname,"exec"),ns)
    fname="dovsg/controller.py"
    cls=next(x for x in trees[fname].body if getattr(x,"name",None)=="Controller")
    names={"project_point_to_pixel","find_need_to_delete_indexes","update_view_dataset"}
    selected=[n for n in cls.body if getattr(n,"name",None) in names]
    assert len(selected)==len(names)
    exec(compile(ast.Module(body=selected,type_ignores=[]),fname,"exec"),ns)
    return ns["ViewDataset"],type("PublishedGeometry",(),{name:ns[name] for name in names})


def observation(rgb,depth,K,pose):
    h,w=depth.shape
    y,x=np.indices((h,w))
    points=np.stack(((x-K[0,2])*depth/K[0,0],(y-K[1,2])*depth/K[1,1],depth),axis=-1).astype(np.float32)
    return {"rgb":rgb.astype(np.float32)/255.,"depth":depth,"intrinsic":K,
            "pose":pose,"point":points,"mask":depth>0}


def init_memory(folder,obs,ViewDataset):
    for name in ("rgb","point","poses","mask","depth"): (folder/name).mkdir(parents=True,exist_ok=True)
    rgb=np.rint(obs["rgb"]*255).astype(np.uint8)
    Image.fromarray(rgb).save(folder/"rgb/000000.jpg",quality=100,subsampling=0)
    np.save(folder/"point/000000.npy",obs["point"]);np.save(folder/"mask/000000.npy",obs["mask"])
    np.save(folder/"depth/000000.npy",obs["depth"]);np.savetxt(folder/"poses/000000.txt",obs["pose"])
    h,w=obs["mask"].shape
    (folder/"metadata.json").write_text(json.dumps({"h":h,"w":w,"K":obs["intrinsic"].tolist(),"dist_coef":[0,0,0,0,0],"length":1}))
    return ViewDataset(folder,interval=1,use_inlier_mask=True,resolution=.01)


def main(source, pairs, output):
    ViewDataset,Controller=official_cpu_functions(source)
    result=[]
    for folder in sorted(x for x in pairs.iterdir() if (x/"event.json").is_file()):
        evidence=json.loads((folder/"event.json").read_bytes()); path=folder/"observations.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==evidence["observations_sha256"]
        with np.load(path,allow_pickle=False) as z:
            obs_before=observation(z["before_rgb"],z["before_depth"],z["K"],z["pose"])
            obs_after=observation(z["after_rgb"],z["after_depth"],z["K"],z["pose"])
        dest=output/folder.name
        memory=init_memory(dest/"previous",obs_before,ViewDataset)
        # Score file is opened only after predictions for both cases have been saved.
        runs={}
        for name,obs in (("unchanged",obs_before),("removed",obs_after)):
            ctrl=Controller();ctrl.view_dataset=copy.deepcopy(memory);ctrl.resolution=.01
            start=time.perf_counter()
            deleted=set(ctrl.find_need_to_delete_indexes({"single_view":obs}))
            detection_ms=(time.perf_counter()-start)*1e3
            start=time.perf_counter()
            ctrl.update_view_dataset({"single_view":obs},list(deleted))
            update_ms=(time.perf_counter()-start)*1e3
            np.save(dest/(name+"-deleted.npy"),np.array(sorted(deleted),dtype=np.int64))
            runs[name]=dict(predicted_deletions=len(deleted),detection_ms=detection_ms,view_update_ms=update_ms,
                            final_voxels=len(ctrl.view_dataset.indexes_colors_mapping_dict))
        sp=folder/"scorer-only.npz"
        assert hashlib.sha256(sp.read_bytes()).hexdigest()==evidence["scorer_only_sha256"]
        with np.load(sp,allow_pickle=False) as truth: target=truth["source_chair_pixels"]
        valid=memory.pixel_index_masks[0]&obs_after["mask"]&target&((obs_after["depth"]-obs_before["depth"])>.02)
        reference=set(memory.pixel_index_mappings[0][valid].tolist())
        assert reference
        removed=set(np.load(dest/"removed-deleted.npy",allow_pickle=False).tolist())
        unchanged=set(np.load(dest/"unchanged-deleted.npy",allow_pickle=False).tolist())
        result.append(dict(scene=folder.name, task=evidence["episode_key"],observations_sha256=evidence["observations_sha256"],
                           resolution_m=.01,previous_voxels=len(memory.indexes_colors_mapping_dict),runs=runs,
                           old_chair_voxels_with_visible_depth_disocclusion=len(reference),
                           removed_matching_reference=len(removed&reference),
                           removed_outside_reference=len(removed-reference),
                           unchanged_also_predicted_removed=len(removed&unchanged)))
    assert len(result)==2
    payload={"scope":"published voxel change detection and view-memory update only; no semantic inference, closed-loop SR/SPL or timing benchmark",
             "pinned_commit":"b355987a1ca586f7756f025820fddc24166d75af","source_sha256":HASHES,"runs":result}
    (output/"result.json").write_text(json.dumps(payload,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("source","pairs","output"):parser.add_argument(name,type=Path)
    opt=parser.parse_args();main(opt.source,opt.pairs,opt.output)
