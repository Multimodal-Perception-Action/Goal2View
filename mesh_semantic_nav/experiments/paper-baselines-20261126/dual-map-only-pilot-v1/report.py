"""Summarize by the frozen IDs; a missing or duplicate episode is an error."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E = ROOT.parent


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def main():
    rows = []
    summary = {}
    for dataset in ("hssd","mp3d"):
        frozen = E/"known-mesh-external-v1"/("freeze-"+dataset+".json")
        pilot = json.loads(frozen.read_bytes())["pilot"]
        expected = {scene+"/"+i for scene, ids in pilot.items() for i in ids}
        local = sorted((ROOT/"episodes"/dataset).glob("*/*.json"))
        assert len(expected) == len(local) == 12
        seen = set()
        group = []
        for path in local:
            data = json.loads(path.read_bytes())
            key, category = data["key"], data["category"]
            assert key in expected and key not in seen
            seen.add(key)
            b,m,policy = data["baseline"],data["map_only"],data["policy"]
            assert b["positions"][0] == m["positions"][0]
            assert (b["spl"] is None) == (m["spl"] is None)
            last = policy["last_check"] or {}
            plans = policy["plans"]
            row = dict(dataset=dataset,episode=key,category=category,old_hit=b["success"],map_hit=m["success"],
                       old_spl=b["spl"],map_spl=m["spl"],old_length=b["length_m"],map_length=m["length_m"],
                       old_steps=len(b["actions"]),map_steps=len(m["actions"]),map_stop=policy["reason"],
                       old_official_distance=b["final"],map_official_distance=m["final"],
                       plans=len(plans),stalls=policy["stalls"],checks=policy["checks"],
                       final_view_count=last.get("visible"),final_subcell_offset=last.get("cell_center_offset_m"))
            group.append(row)
        rows += group
        summary[dataset] = dict(freeze_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),episodes=len(group),
                                spl_n=sum(r["old_spl"] is not None for r in group),
                                old_hits=sum(r["old_hit"] for r in group),map_hits=sum(r["map_hit"] for r in group),
                                old_spl=mean(r["old_spl"] for r in group),map_spl=mean(r["map_spl"] for r in group),
                                both=sum(r["old_hit"]*r["map_hit"] for r in group),
                                lost=[r["episode"] for r in group if r["old_hit"]>r["map_hit"]],
                                gained=[r["episode"] for r in group if r["map_hit"]>r["old_hit"]],
                                common_success_length_old=mean(r["old_length"] for r in group if r["old_hit"]*r["map_hit"]),
                                common_success_length_new=mean(r["map_length"] for r in group if r["old_hit"]*r["map_hit"]))
    with (ROOT/"paired.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
