"""Join supplementary rollouts to the frozen transfer archive by episode, verify, and export Table V."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PREVIOUS = ROOT.parent / "external-full-dual-transfer-v1/results"


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def nullable(s):
    return float(s) if s else None


def main():
    shared = load(PREVIOUS / "summary.csv")
    all_rows = load(PREVIOUS / "full-paired.csv")
    prior = {(r["dataset"], r["episode"]): r for r in all_rows if r["method"] == "habitat_snap"}
    runs = load(OUT / "full-episodes.csv")
    assert len(prior) == len(runs) == 3443 and set(prior) == {(r["dataset"],r["episode"]) for r in runs}
    for r in runs:
        p = prior[r["dataset"], r["episode"]]
        assert (r["candidate_digest"],r["candidates"],r["new_success"]) == (p["candidate_sha256"],p["candidates"],p["success"])
        assert nullable(r["new_spl"]) == nullable(p["spl"])
        assert not p["old_shared_hit"] and not p["old_shared_spl"]
    measured = json.loads((OUT / "full-summary.json").read_text())
    for s in measured:
        ds = s["dataset"]
        paired = [r for r in runs if r["dataset"]==ds]
        hits = sum(int(r["success"]) for r in paired)
        finite = [float(r["spl"]) for r in paired if r["spl"]]
        assert len(paired) == s["n"] and hits == s["hits"] and len(finite) == s["spl_n"]
        assert isclose(hits/len(paired),s["sr"]) and isclose(mean(finite),s["spl"])
        row = next(r for r in shared if r["dataset"]==ds and r["method"]=="habitat_snap")
        assert not row["old_shared_sr"] and not row["old_shared_spl"]
        assert int(row["hit"]) == sum(int(r["new_success"]) for r in paired)
        row.update(old_shared_sr=s["sr"],old_shared_spl=s["spl"],old_gains=s["new_gains"],old_losses=s["new_losses"])
    with (OUT / "complete-transfer-summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=shared[0].keys())
        writer.writeheader()
        writer.writerows(shared)
    print(json.dumps(measured,indent=2))


if __name__ == "__main__":
    main()
