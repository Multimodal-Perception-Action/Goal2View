"""Run the upstream Clio-batch method on the authors' Office graph with local model weights."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(root / "site"), str(root / "official")]
    import open_clip
    import spark_dsg as dsg
    import torch
    import yaml
    from clio_batch.object_cluster import cluster_3d

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        raise RuntimeError("Expected a CPU-only run")
    graph_hash = sha256(args.graph)
    if graph_hash != "24fec3b3fb95d78a58b70d6e777b0ece3a167aac50184b2a75de438b9a6674ab":
        raise ValueError("Input differs from the authors' frozen Office/open_fine graph")
    config = root / "official/clio_eval/experiments/configs/cluster/large_delta_00001_oc.yaml"
    frozen = json.loads((root.parent / "frozen" / "freeze.json").read_text())
    task_file = args.output / "task-categories.yaml"
    task_file.write_text(yaml.safe_dump([name.replace("_", " ") for name in frozen["categories"]]))
    # Use the local copy of the same checkpoint without querying remote model registries.
    create_model = open_clip.create_model_and_transforms

    def load_local(model_name, pretrained, **kwargs):
        if (model_name, pretrained) != ("ViT-H-14", "laion2B_s32B_b79K"):
            raise ValueError("Unexpected model or checkpoint")
        return create_model(model_name, pretrained=str(args.weights), **kwargs)

    open_clip.create_model_and_transforms = load_local
    start = time.perf_counter()
    graph = cluster_3d(str(args.graph), str(task_file), str(args.output),
                       str(config), "ViT-H-14", 0.2601, False, 0.0, False)
    clustering_seconds = time.perf_counter() - start
    segments = graph.get_layer(dsg.DsgLayers.SEGMENTS).num_nodes()
    objects = graph.get_layer(dsg.DsgLayers.OBJECTS).num_nodes()
    output_graph = args.output / "clio-dsg.json"
    graph.save(str(output_graph))
    del graph
    reloaded = dsg.DynamicSceneGraph.load(str(output_graph))
    counts = [reloaded.get_layer(layer).num_nodes() for layer in
              (dsg.DsgLayers.SEGMENTS, dsg.DsgLayers.OBJECTS)]
    if counts != [segments, objects] or not 0 < objects <= segments:
        raise RuntimeError("Saved graph verification failed")
    result = {
        "dataset": "Clio authors' Office, trial_0/open_fine",
        "scope": "upstream graph clustering with six HSSD category prompts",
        "upstream_clio": "f912b7c08fb0e029d80fd6b05eccee5009199ce4",
        "device": "cpu", "checkpoint": str(args.weights),
        "checkpoint_sha256": sha256(args.weights),
        "input_sha256": graph_hash, "config_sha256": sha256(config),
        "tasks": yaml.safe_load(task_file.read_text()),
        "segments": segments, "objects": objects, "reload_counts": counts,
        "model_load_and_cluster_seconds": clustering_seconds,
        "output_bytes": output_graph.stat().st_size, "output_sha256": sha256(output_graph),
        "navigation_metrics": None,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
