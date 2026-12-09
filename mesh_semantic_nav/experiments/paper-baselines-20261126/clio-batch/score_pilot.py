"""Verify the twelve original Habitat episode scores produced by the shared controller."""
import hashlib
import json
import math
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    frozen = root.parent / "frozen"
    ids = frozen / "smoke-ids.txt"
    manifest = json.loads((frozen / "freeze.json").read_text())
    assert hashlib.sha256(ids.read_bytes()).hexdigest() == manifest["files_sha256"]["smoke-ids.txt"]
    inputs = {r["key"]:r for r in map(json.loads,(frozen/"policy-inputs.jsonl").read_text().splitlines())}
    episodes = []
    sources = root/"hssd-nav-v1"/"official-run"/"paired-v1"/"pilot"/"dual"
    for key in ids.read_text().splitlines():
        scene, eid = key.split("/")
        result = json.loads((sources/scene/(eid+".json")).read_bytes())
        assert key == result["key"] and result["category"] == inputs[key]["category"]
        assert len(result["positions"]) == len(result["actions"]) + 1
        assert math.dist(result["positions"][0], inputs[key]["start_position"]) < .01
        success = float(result["actions"][-1] == "stop" and result["final_geodesic"] < .1)
        spl = success * result["initial_geodesic"] / max(result["initial_geodesic"], result["length_m"])
        assert result["success"] == success and abs(result["spl"] - spl) < .0001
        episodes.append({k:result[k] for k in ("key", "category", "success", "spl", "steps", "stop_reason", "length_m", "final_geodesic")})
    assert len(episodes) == manifest["smoke_count"] == 12
    def agg(group):
        return {"n":len(group), "hits":sum(int(x["success"]) for x in group),
                "first_action_stop":sum(x["steps"] == 1 for x in group),
                "episodes_with_movement":sum(x["length_m"] > 1e-5 for x in group),
                "sr":sum(x["success"] for x in group)/len(group), "spl":sum(x["spl"] for x in group)/len(group)}
    summary = {"method":"HSSD Mesh-instance oracle, sparse RGB-D/CLIP, upstream Clio-batch, shared DualMap controller",
               "scores":agg(episodes), "by_scene":{scene:agg([r for r in episodes if r["key"].split("/")[0]==scene]) for scene in manifest["smoke_scenes"]},
               "tested_episodes":episodes}
    output = root/"hssd-nav-v1"/"summary.json"
    output.write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary["scores"]))


if __name__ == "__main__":
    main()
