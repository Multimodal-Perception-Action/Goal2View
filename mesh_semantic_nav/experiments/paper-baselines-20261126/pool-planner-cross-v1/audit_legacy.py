"""Check the new executions against archived equal-input runs, without changing scores."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main(base, phase):
    base = Path(base)
    archive = read(E/"known-mesh-external-v1/readout/by-episode.csv")
    output = {}
    for ds, source in [("hssd", "hssd-surface-transfer-v1"), ("mp3d","mp3d-multifloor-v1")]:
        old = {r["key"]:r for r in archive if r["dataset"] == ds}
        nav = {r["key"]:r for r in read(E/source/"full-episodes.csv")}
        scores = {}
        for group, prefix in [("wide/mapg","mapg_near"),("wide/visibility","dual_view")]:
            ct = Counter()
            for row in read(base/"pools"/(ds+"-"+phase+".csv")):
                if row["group"] != group:
                    continue
                previous = old[row["key"]]
                assert previous["instance"] == row["instance"]
                ct["fixed_instance_checked"] += 1
                if row["candidates"] != previous["candidate_count"] or row["candidates"] != row["raw"]:
                    ct["resampled"] += 1
                    continue
                ct["unchanged_count"] += 1
                ct["hit_disagreements"] += int(previous[prefix+"_success"] != row["hit"])
                ct["length_diff_over_1cm"] += int(abs(float(previous[prefix+"_length_m"])-float(row["length"])) > .01)
            scores[group] = dict(ct)
        ct = Counter()
        for row in read(base/"route"/(ds+"-"+phase+".csv")):
            if row["group"] != "detour":
                continue
            previous = nav[row["key"]]
            ct["paired"] += 1
            ct["hit_disagreements"] += int(previous["success"] != row["hit"])
            ct["length_diff_over_1cm"] += int(abs(float(previous["length_m"])-float(row["length"])) > .01)
        scores["detour_vs_original_surface"] = dict(ct)
        output[ds] = scores
    path = base / (phase + "-legacy-audit.json")
    path.write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__":
    main(*sys.argv[1:])

