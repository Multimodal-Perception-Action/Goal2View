"""Summarize independently recorded Habitat actions, scores and first entries."""
from pathlib import Path
import csv
import gzip
import json
import statistics
import sys

D = Path(__file__).resolve().parent

def summarize(rows):
    entered = sum(r["entered"] for r in rows)
    ok = sum(r["success"] for r in rows)
    spl = [r["spl"] for r in rows if r["spl"] is not None]
    assert ok <= entered
    return {
        "episodes": len(rows), "success": ok, "sr": ok / len(rows),
        "spl": statistics.mean(spl) if spl else None, "n_spl": len(spl),
        "entered": entered, "entry_rate": entered / len(rows),
        "success_given_entry": ok / entered if entered else None,
        "entered_no_success": entered - ok,
        "wrong_stops": sum(r["stop"] and not r["success"] for r in rows),
        "step_limit_no_stop": sum(not r["stop"] for r in rows),
        "model_seconds": sum(r["model_seconds"] for r in rows),
        "action_steps": sum(r["steps"] for r in rows),
    }

def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def main(phase):
    if phase == "pilot":
        keys = (D.parent / "frozen/smoke-ids.txt").read_text().splitlines()
        assert len(keys) == 12
    elif phase == "full":
        with (D.parent / "external-four-v1/results/paired-1248.csv").open(encoding="utf-8-sig") as f:
            keys = [r["key"] for r in csv.DictReader(f)]
        assert len(keys) == 1248
    else:
        raise ValueError(phase)
    assert len(keys) == len(set(keys))
    episodes = []
    for key in keys:
        with gzip.open(D / "stop-runs" / (key + ".json.gz"), "rt") as f:
            record = json.load(f)
        steps = record["steps"]
        stop = steps[-1]["action"] == 0
        assert key == record["key"] and len(steps) + 1 == len(record["positions"])
        assert stop or len(steps) == 500
        assert record["success"] == int(stop and record["final"] is not None and record["final"] < .1)
        entered = record["first_entry"] is not None
        assert not record["success"] or entered
        episodes.append(dict(key=key, scene=key.split("/")[0], category=record["category"],
                             success=record["success"], spl=record["spl"], entered=int(entered),
                             first_entry=record["first_entry"], stop=int(stop), steps=len(steps),
                             length_m=record["length_m"], initial=record["initial"], final=record["final"],
                             model_seconds=sum(s["seconds"] for s in steps)))
    dst = D / "results" / ("stop-" + phase)
    dst.mkdir(parents=True, exist_ok=True)
    write(dst / "episodes.csv", episodes)
    write(dst / "scenes.csv", [dict(scene=s, **summarize([r for r in episodes if r["scene"] == s]))
                               for s in sorted({r["scene"] for r in episodes})])
    summary = summarize(episodes)
    (dst / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("STOPWATCH_METRICS", phase, summary, flush=True)

if __name__ == "__main__":
    main(sys.argv[1])

