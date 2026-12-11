"""Convert task-independent HSSD RGB-D to the native recorder, then query DovSG.

Shared with Clio are camera positions, RGB-D, intrinsics and the Habitat
controller. Instance masks, HSSD object IDs and scored viewpoints are excluded.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

from run_semantic_replay import controller, prepare, state


HABITAT_TO_ZUP = np.array([[1.,0.,0.,0.],[0.,0.,-1.,0.],[0.,1.,0.,0.],[0.,0.,0.,1.]])
RES = .05


def save_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def recorder(scene, out):
    manifest = json.loads((scene/"manifest.json").read_text())
    if manifest["world_frame"] != "Habitat Y-up" or len(manifest["frames"]) != 16:
        raise ValueError("Expected the same frozen 16 camera views used by Clio")
    subset = out/"rgbd"
    subset.mkdir(exist_ok=True, parents=True)
    files, signatures = [], []
    for item in manifest["frames"]:
        src = scene/item["file"]
        if hashlib.sha256(src.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Frame hash changed: " + src.name)
        with np.load(src, allow_pickle=False) as z:
            rgb, depth, K, pose = [z[k] for k in ("rgb", "depth", "K", "camera_to_world")]
        if not np.allclose(pose[:3,:3].T@pose[:3,:3], np.eye(3), atol=1e-5):
            raise ValueError("Invalid camera rotation: " + src.name)
        dst = subset/src.name
        # The coordinate conversion is applied only to world coordinates. Rays are
        # already OpenCV camera x-right/y-down/z-forward in the shared renderer.
        np.savez_compressed(dst, rgb=rgb, depth=depth, K=K, pose=HABITAT_TO_ZUP@pose)
        files.append(dst)
        signatures.append({"file":src.name, "source_sha256":item["sha256"],
                           "input_fields":["rgb","depth","K","camera_to_world"],
                           "depth_pixels":int((depth>0).sum())})
    prepare(files, out/"recorder")
    save_json(out/"recorder-source.json", {"view_source_sha256":manifest["view_manifest_sha256"],
                                          "frames":signatures})


def query_map(scene_id, work, maps, source, categories):
    import torch
    from dovsg.navigation.instances_localizer import InstanceLocalizer
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    torch.cuda.manual_seed_all(999)
    obj = state(work/"native", work/"recorder", controller(source))
    obj.get_view_dataset()
    obj.get_semantic_memory()
    empty_after_filter = False
    try:
        obj.get_instances()
    except ValueError as exc:
        # The pinned native method concatenates the index lists even when
        # every object failed its three-view minimum. Inspect that exact
        # native frame; all other errors propagate to the run supervisor.
        tb = exc.__traceback__
        native = None
        while tb is not None:
            summary = tb.tb_frame.f_code
            if Path(summary.co_filename).resolve() == (source/"dovsg/memory/instances/instance_process.py").resolve() and summary.co_name=="get_instances" and tb.tb_lineno==160:
                native = tb.tb_frame.f_locals["objects"]
            tb = tb.tb_next
        if native is None or len(native)!=0 or "at least one array" not in str(exc):
            raise
        obj.instance_objects = native
        empty_after_filter = True
    arrays, entities = {}, []
    if obj.instance_objects:
        obj.get_instance_scene_graph(is_visualize=False)
        engine = InstanceLocalizer(obj.view_dataset, obj.instance_objects)
        for ordinal, category in enumerate(categories):
            label = category.replace("_", " ")
            # Run the native single-object branch; expose its winning instance's
            # footprint to the common controller. The centroid equivalence check
            # catches version changes to that selection rule.
            center = engine.localize_AonB(label, None)
            text = engine.calculate_clip_and_st_embeddings_for_queries([label])
            sim = obj.instance_objects.compute_similarities(text, device=text.device)
            index = int(sim.argmax().item())
            xyz = np.asarray(obj.view_dataset.index_to_point(obj.instance_objects[index]["indexes"]))
            if not np.allclose(center, xyz.mean(axis=0), atol=1e-5):
                raise RuntimeError("Upstream grounding index/centroid mismatch")
            world = xyz@HABITAT_TO_ZUP[:3,:3]
            xz = np.rint(world[:,[0,2]]/RES).astype(int)
            lo = xz.min(axis=0)
            uv = xz-lo
            mask = np.zeros(tuple((uv.max(axis=0)+1)[::-1]), dtype=np.bool_)
            mask[uv[:,1],uv[:,0]] = True
            arrays[str(ordinal)] = mask
            entities.append(dict(node_id=ordinal, category=category, origin_xz=lo.tolist(),
                                 min_y=float(world[:,1].min()), max_y=float(world[:,1].max()),
                                 native_instance_index=index, clip_score=float(sim.max().item())))
    maps.mkdir(exist_ok=True, parents=True)
    target = maps/(scene_id+".npz")
    with target.with_suffix(".partial").open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    target.with_suffix(".partial").replace(target)
    save_json(maps/(scene_id+".json"), {"scene":scene_id,"resolution":RES,"entities":entities,
              "native_instance_count":len(obj.instance_objects), "empty_after_native_filter":empty_after_filter,
              "method":"DovSG native CLIP top-1 + shared HSSD controller",
              "target_masks_from_renderer":False, "npz_sha256":hashlib.sha256(target.read_bytes()).hexdigest()})


if __name__=="__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("action", choices=["prepare","map"])
    p.add_argument("scene")
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    repo = Path(os.environ["DOVSG_E"]).parent
    work = a.out/"scenes"/a.scene
    if a.action=="prepare":
        recorder(a.frames/a.scene, work)
    else:
        categories = json.loads((repo/"frozen/freeze.json").read_text())["categories"]
        query_map(a.scene, work, a.out/"semantic_maps", repo/"dovsg-prep/official", categories)
