import csv
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / "mp3d-objectnav-transfer-v1"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    release = OLD / "paired-release" / "episodes.csv"
    with release.open(encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if r["method"] == "dual"]
    tasks = {}
    maps = {}
    for row in rows:
        scene, episode = row["scene"], row["episode"]
        group = "remaining"
        if row["success"] == "0" and row["steps"] == "1" and row["termination"] == "no_same_floor_plan":
            if scene not in maps:
                maps[scene] = json.loads((OLD / "maps/known" / (scene+".json")).read_bytes())["entities"]
            track = json.loads((OLD / "runs/dual" / scene / (episode+".json")).read_bytes())
            assert track["actions"] == ["stop"] and not track["plans"]
            y = track["positions"][0][1]
            matches = [a for a in maps[scene] if a["category"] == row["category"]]
            assert matches
            group = "height" if not any(a["max_y"] >= y-.3 and a["min_y"] <= y+2.1 for a in matches) else "other"
        tasks.setdefault(scene, {})[episode] = group
    groups = [v for eps in tasks.values() for v in eps.values()]
    assert (len(groups), groups.count("height"), groups.count("other")) == (2195,227,280)
    sources = [release, OLD/"frozen/freeze.json", OLD/"episode_eval.py", OLD/"geometry.py", OUT.parent/"dual_map/hssd_policy.py", OUT.parent/"visibility-endpoint-v1/policy.py"]
    obj = dict(tasks=tasks, hashes={str(p.relative_to(OUT.parent)):digest(p) for p in sources})
    file = OUT/"manifest.json"
    if file.exists():
        assert json.loads(file.read_bytes()) == obj
    else:
        file.write_text(json.dumps(obj, sort_keys=True))
if __name__ == "__main__":
    main()
