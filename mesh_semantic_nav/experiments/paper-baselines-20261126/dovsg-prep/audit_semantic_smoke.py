"""Post-hoc audit of saved predictions from DovSG, with no model fitting."""
import argparse
from collections import Counter
import json
import pickle
from pathlib import Path

import numpy as np


def load(path):
    with path.open("rb") as file:
        return pickle.load(file)


def main(run, scene, out):
    from dovsg.navigation.instances_localizer import InstanceLocalizer
    result = {}
    initial = run/"initial/step_0"
    views = load(initial/"view_dataset.pkl")
    source_voxels = set()
    frames = []
    for i, file in enumerate(sorted((initial/"semantic_memory").glob("*.pkl"))):
        det = load(file)
        with np.load(scene/"scorer-only"/("initial-"+str(i)+".npz")) as truth:
            target = truth["previous_chair_pixels"]
        px = target & views.pixel_index_masks[i]
        source_voxels.update(views.pixel_index_mappings[i][px].tolist())
        overlaps=[]
        for idx, m in enumerate(det["mask"]):
            ov = (m&target).sum() / max(1,(m|target).sum())
            overlaps.append({"label":det["classes"][det["class_id"][idx]],"iou":float(ov)})
        frames.append(dict(available_chair_prompt="chair" in det["classes"], best=sorted(overlaps,key=lambda x:-x["iou"])[:3]))
    result["initial_image_predictions"]=frames
    engine = None
    for phase, step in (("initial",0),("unchanged",1),("removed",1)):
        mem = run/phase/("step_"+str(step))
        objects = load(mem/"instance_objects.pkl")
        native_views = load(mem/"view_dataset.pkl")
        if engine is None:
            engine = InstanceLocalizer(native_views, objects, device="cpu")
            text = engine.calculate_clip_and_st_embeddings_for_queries(["chair"])
        sims = objects.compute_similarities(text,device=text.device).flatten().tolist()
        rows=[]
        for inst, score in zip(objects,sims):
            voxels = set(inst["indexes"])
            labels=np.atleast_1d(inst["class_name"]).tolist()
            rows.append(dict(majority=Counter(labels).most_common(), iou=len(voxels&source_voxels)/len(voxels|source_voxels), native_query_cosine=score))
        engine.view_dataset=native_views
        engine.instances_objects=objects
        winner=int(np.argmax(sims))
        native_xyz=engine.localize_AonB("chair",None)
        expected=np.asarray(native_views.index_to_point(objects[winner]["indexes"])).mean(axis=0)
        if not np.allclose(native_xyz,expected,atol=1e-5):
            raise ValueError("Native chair query disagrees with retrieval selection")
        result[phase]={"unrestricted_best_overlap":max(rows,key=lambda x:x["iou"],default=None),
                      "native_clip_query_winner":max(rows,key=lambda x:x["native_query_cosine"],default=None)}
    out.write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(__doc__)
    for arg in ("run","scene","output"):
        p.add_argument(arg,type=Path)
    a = p.parse_args()
    main(a.run,a.scene,a.output)
