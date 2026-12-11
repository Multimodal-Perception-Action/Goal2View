"""Post-run diagnostic only: label observed source instances using the HSSD catalogue."""
import argparse
import csv
import json
import struct
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("hssd", type=Path)
    p.add_argument("graphs", type=Path)
    args = p.parse_args()
    project = Path(__file__).resolve().parent
    tasks = json.loads((project.parent/"frozen/freeze.json").read_text())
    with (args.hssd/"habitat/semantics/objects.csv").open(encoding="utf8") as stream:
        catalog = {row["id"]:row["main_category"] for row in csv.DictReader(stream)}
    results = {}
    for sid in tasks["smoke_scenes"]:
        state = json.loads((args.graphs/sid/"result.json").read_bytes())
        segments = json.loads((args.graphs/sid/"segments.json").read_bytes())
        with (args.hssd/"assembled/scenes"/(sid+".glb")).open("rb") as stream:
            magic, version, _, size, chunk = struct.unpack("<4sIII4s", stream.read(20))
            assert (magic, version, chunk) == (b"glTF", 2, b"JSON")
            nodes = json.loads(stream.read(size))["nodes"]
        part = [catalog.get(nodes[s["mesh_instance"]]["extras"]["fp_asset"],"unknown") for s in segments.values()]
        all_objects = [catalog.get(n["extras"]["fp_asset"],"unknown") for n in nodes if "fp_asset" in n.get("extras",{})]
        supported, observed = Counter(all_objects), Counter(part)
        identities = {symbol:catalog.get(nodes[s["mesh_instance"]]["extras"]["fp_asset"],"unknown")
                      for symbol,s in segments.items()}
        predictions = json.loads((args.graphs/"semantic_maps"/(sid+".json")).read_bytes())["entities"]
        correspondence = [{"prediction":o["category"], "score":o["cosine"],
                           "member_source_categories":[identities[x] for x in o["clio_segment_members"]]}
                          for o in predictions]
        results[sid] = {"frozen_categories":{c:{"source_instances":supported[c],"with_visual_feature":observed[c],
                        "clio_outputs_classified_as":state["predicted_categories"].get(c,0)} for c in tasks["categories"]},
                        "all_observed":len(part), "observed_from_target_categories":sum(observed[c] for c in tasks["categories"]),
                        "output_source_membership":correspondence}
    result = {"scope":"post-hoc instance-category coverage; no feedback to mapping or scoring", "scenes":results}
    (args.graphs/"coverage-audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(results))


if __name__ == "__main__":
    main()
