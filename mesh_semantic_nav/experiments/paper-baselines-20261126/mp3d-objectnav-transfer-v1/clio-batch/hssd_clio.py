"""Build Clio inputs from target-independent HSSD mapping views and export query footprints."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

ROOT = Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/clio-batch')
sys.path[:0] = [str(ROOT / "site"), str(ROOT / "official")]
VIEW_LIMIT = 2
MIN_PIXELS = 64
SEM_RES = .025


def read_observations(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    frames = []
    candidates = defaultdict(list)
    for meta in manifest["frames"]:
        filename = folder / meta["file"]
        if hashlib.sha256(filename.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("Frame provenance mismatch")
        with np.load(filename) as record:
            frame = dict(record)
        frame_index = len(frames)
        frames.append(frame)
        identities, counts = np.unique(frame["instance"][frame["depth"] > 0], return_counts=True)
        for object_id, count in zip(identities, counts):
            if object_id >= 0 and count >= MIN_PIXELS:
                candidates[int(object_id)].append((int(count), frame_index))
    return frames, candidates


def extract(frame, object_id):
    rgb = frame["rgb"]
    depth = frame["depth"]
    k, pose = frame["K"], frame["camera_to_world"]
    mask = (frame["instance"] == object_id) & (depth > 0)
    rr, cc = np.nonzero(mask)
    top, left = np.maximum((rr.min() - 2, cc.min() - 2), 0)
    bottom, right = np.minimum((rr.max() + 3, cc.max() + 3), mask.shape)
    crop = np.where(mask[:, :, None], rgb, np.uint8(127))[top:bottom, left:right]
    # Only triangles wholly belonging to the same visible surface are retained.
    row, col = np.indices(mask.shape)
    xyz = np.stack([(col - k[0, 2])*depth/k[0, 0], (row - k[1, 2])*depth/k[1, 1], depth], axis=2)
    grid = np.arange(mask.size).reshape(mask.shape)
    tl, tr, bl, br = grid[:-1,:-1], grid[:-1,1:], grid[1:,:-1], grid[1:,1:]
    triangles = np.concatenate([np.stack([tl,tr,bl],axis=-1).reshape(-1,3),
                                np.stack([tr,br,bl],axis=-1).reshape(-1,3)])
    triangles = triangles[mask.ravel()[triangles].all(axis=1)]
    if len(triangles):
        spread = np.ptp(depth.ravel()[triangles], axis=1)
        triangles = triangles[spread <= .08]
    if not len(triangles):
        return None
    pixels, invert = np.unique(triangles, return_inverse=True)
    vertices = xyz.reshape(-1,3)[pixels] @ pose[:3,:3].T + pose[:3,3]
    colors = rgb.reshape(-1,3)[pixels].astype(float) / 255
    return crop, vertices, colors, invert.reshape(-1,3)


def build_segments(folder, dsg, encoder, preprocess, torch):
    frames, candidates = read_observations(folder)
    output = dsg.DynamicSceneGraph([dsg.DsgLayers.SEGMENTS, dsg.DsgLayers.OBJECTS])
    origins = {}
    crops, pending = [], []
    for identity, options in sorted(candidates.items()):
        views = []
        for _, fi in sorted(options, key=lambda pair:(-pair[0],pair[1])):
            data = extract(frames[fi], identity)
            if data is None:
                continue
            crop, verts, colors, faces = data
            crop_index = len(crops)
            crops.append(preprocess(Image.fromarray(crop)))
            views.append((fi, crop_index, verts, colors, faces))
            if len(views) == VIEW_LIMIT:
                break
        if views:
            pending.append((identity, views))
    if not crops:
        raise ValueError("No valid object crops after geometry checks")
    embeddings = []
    with torch.inference_mode():
        for i in range(0, len(crops), 2):
            embeddings.extend(encoder.encode_image(torch.stack(crops[i:i+2])).float().cpu().numpy())
    features = np.array(embeddings)
    if features.shape != (len(crops), 1024) or not np.isfinite(features).all():
        raise ValueError("Unexpected OpenCLIP image features")
    for identity, views in pending:
        coords, colors, triangles, count = [], [], [], 0
        for _, _, v, c, f in views:
            coords.append(v); colors.append(c); triangles.append(f + count)
            count += len(v)
        coords = np.vstack(coords)
        lo, hi = coords.min(0), coords.max(0)
        center = (lo + hi)/2
        attrs = dsg.KhronosObjectAttributes()
        attrs.position = center
        attrs.bounding_box = dsg.BoundingBox(np.maximum(hi-lo,1e-5), center)
        attrs.semantic_feature = features[[v[1] for v in views]].mean(axis=0).reshape(-1,1)
        attrs.mesh().set_vertices(np.vstack([(coords-center).T, np.vstack(colors).T]))
        attrs.mesh().set_faces(np.vstack(triangles).T)
        node = dsg.NodeSymbol("s", identity).value
        output.add_node(dsg.DsgLayers.SEGMENTS, node, attrs)
        origins[str(node)] = {"mesh_instance": identity, "view_indexes": [v[0] for v in views]}
    return output, origins, len(crops), len(frames)


def export_maps(graph, dsg, tasks, task_features, scene, out):
    task_features = task_features / np.linalg.norm(task_features,axis=1,keepdims=True)
    arrays, entities = {}, []
    for ordinal, obj in enumerate(graph.get_layer(dsg.DsgLayers.OBJECTS).nodes):
        feature = obj.attributes.semantic_feature.reshape(-1)
        scores = task_features @ (feature / np.linalg.norm(feature))
        winner = int(scores.argmax())
        if scores[winner] < .2601-1e-6:
            raise ValueError("Found object below Clio pruning threshold")
        coords, triangles, count = [], [], 0
        for child in sorted(obj.children()):
            attrs = graph.get_node(child).attributes
            xyz = attrs.mesh().get_vertices()[:3].T + attrs.position
            coords.append(xyz)
            triangles.append(attrs.mesh().get_faces().T + count)
            count += len(xyz)
        if not coords:
            raise RuntimeError("Clio object has no segment members")
        coords = np.vstack(coords)
        lo = np.floor(coords[:,[0,2]].min(axis=0)/SEM_RES).astype(int) - 1
        hi = np.ceil(coords[:,[0,2]].max(axis=0)/SEM_RES).astype(int) + 1
        mask = np.zeros(tuple((hi-lo+1)[::-1]), np.uint8)
        xy = np.rint((coords[:,[0,2]]/SEM_RES-lo)*256).astype(np.int32)
        for tri in xy[np.vstack(triangles)]:
            cv2.fillConvexPoly(mask, tri, 1, shift=8)
        arrays[str(ordinal)] = mask.astype(bool)
        entities.append(dict(node_id=ordinal, category=tasks[winner], origin_xz=lo.tolist(),
                         min_y=float(coords[:,1].min()), max_y=float(coords[:,1].max()),
                         clio_node_id=str(obj.id.value), cosine=float(scores[winner]),
                         clio_segment_members=[str(x) for x in sorted(obj.children())]))
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out/(scene+".npz"), **arrays)
    results = {"scene":scene, "resolution":SEM_RES, "entities":entities,
               "counts":dict(Counter(x["category"] for x in entities))}
    (out/(scene+".json")).write_text(json.dumps(results, separators=(",",":")))
    return results["counts"]


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("frames", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("scenes", nargs="+")
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import open_clip
    import spark_dsg as dsg
    import torch
    import yaml
    from clio_batch import helpers
    from clio_batch import object_cluster
    torch.set_num_threads(2)
    if hashlib.sha256((ROOT/"official/clio_eval/experiments/configs/cluster/large_delta_00001_oc.yaml").read_bytes()).hexdigest() != "fec561d4b08ed868644c6a55b98cb96ad4591431f32931f8a9d0b5cc12b58ce9":
        raise ValueError("Upstream clustering configuration differs")
    tasks = json.loads((Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/mp3d-objectnav-transfer-v1/frozen/freeze.json')).read_bytes())["categories"]
    prompts = [x.replace("_"," ") for x in tasks]
    # Cache one actual H/14 model for image and text features and for the upstream method.
    model = open_clip.create_model_and_transforms("ViT-H-14", pretrained=str(args.weights), device="cpu")
    model[0].eval()
    def same_model(name, pretrained, device):
        if (name, pretrained, device) != ("ViT-H-14","laion2B_s32B_b79K","cpu"):
            raise ValueError("Unexpected upstream backend")
        return model
    open_clip.create_model_and_transforms = same_model
    texts = helpers.ClipHandler("ViT-H-14").get_text_clip_features(prompts)
    # The Clio-tagged Spark Python binding names centre/dimensions, while upstream
    # Clio's no-input-edges branch asks for min/max. These inputs are axis-aligned.
    legacy_intersection = object_cluster.bboxes_intersect
    def intersect(a, b, epsilon=0.0):
        def limits(box):
            center, half = box.world_P_center, box.dimensions / 2
            return SimpleNamespace(min=center-half, max=center+half)
        return legacy_intersection(limits(a), limits(b), epsilon)
    object_cluster.bboxes_intersect = intersect
    for scene in args.scenes:
        folder = args.out/scene
        folder.mkdir(exist_ok=True, parents=True)
        if (folder/"result.json").exists():
            raise FileExistsError(folder/"result.json")
        file = folder/"task-categories.yaml"
        if file.exists() and yaml.safe_load(file.read_text()) != prompts:
            raise ValueError("Incompatible cached category configuration")
        if not file.exists():
            file.write_text(yaml.safe_dump(prompts))
        input_dsg = folder/"input-dsg.json"
        if input_dsg.exists():
            provenance = json.loads((folder/"segments.json").read_bytes())
            crops = sum(len(item["view_indexes"]) for item in provenance.values())
            frame_count = len(json.loads((args.frames/scene/"manifest.json").read_bytes())["frames"])
            if len(provenance) != dsg.DynamicSceneGraph.load(str(input_dsg)).get_layer(dsg.DsgLayers.SEGMENTS).num_nodes():
                raise ValueError("Invalid persisted pre-cluster input")
        else:
            graph, provenance, crops, frame_count = build_segments(args.frames/scene, dsg, model[0], model[2], torch)
            graph.save(str(input_dsg))
            (folder/"segments.json").write_text(json.dumps(provenance))
        print(scene, len(provenance), "observed source instances", crops, "measured crops", flush=True)
        graph = object_cluster.cluster_3d(str(input_dsg), str(file), str(folder),
                           str(ROOT/"official/clio_eval/experiments/configs/cluster/large_delta_00001_oc.yaml"),
                           "ViT-H-14", .2601, False, 0., False)
        graph.save(str(folder/"clio-dsg.json"))
        loaded = dsg.DynamicSceneGraph.load(str(folder/"clio-dsg.json"))
        if loaded.get_layer(dsg.DsgLayers.SEGMENTS).num_nodes() != len(provenance):
            raise ValueError("Round-trip validation failed")
        counts = export_maps(loaded, dsg, tasks, texts, scene, args.out/"semantic_maps")
        if sum(counts.values()) != loaded.get_layer(dsg.DsgLayers.OBJECTS).num_nodes():
            raise RuntimeError("Output query map disagrees with saved object graph")
        result = dict(scene=scene, frames=frame_count, measured_crops=crops, observed_instances=len(provenance),
                      kept_objects=sum(counts.values()), predicted_categories=counts,
                      method="MP3D annotated instance masks, rendered visual embeddings, official Clio-batch",
                      model="ViT-H-14/laion2B_s32B_b79K", navigation_metrics=None)
        (folder/"result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    import fcntl
    task_scene=sys.argv[-1]
    task_out=Path(sys.argv[-2])
    task_out.mkdir(exist_ok=True,parents=True)
    with (task_out/(task_scene+".lock")).open("a") as task_lock:
        fcntl.flock(task_lock,fcntl.LOCK_EX)
        if not (task_out/task_scene/"result.json").is_file():
            main()

