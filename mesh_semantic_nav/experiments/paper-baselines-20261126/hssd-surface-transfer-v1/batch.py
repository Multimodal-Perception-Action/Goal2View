import csv
import fcntl
import hashlib
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent
E = OUT.parent


def run_phase(phase, keys):
    def worker(scene):
        path = OUT / "logs" / (phase + "-" + scene + ".log")
        with path.open("a") as log:
            subprocess.run([sys.executable, "-u", str(OUT / "run_scene.py"), scene, phase],
                           cwd=os.environ["L"], stdout=log, stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get("SURFACE_LANES", "6"))) as pool:
        list(pool.map(worker, sorted({k.split("/")[0] for k in keys})))
    records = []
    for key in sorted(keys):
        r = json.loads((OUT / "runs" / (key + ".json")).read_bytes())
        assert key == r["key"] and len(r["actions"])+1 == len(r["positions"])
        assert 0 < len(r["actions"]) <= 500
        records.append({k:r[k] for k in ("key","category","success","old_success","spl","old_spl","initial","final","length_m","stop")})
    n = len(records)
    finite = [r for r in records if r["spl"] is not None]
    result = {"tasks":n, "scenes":len({r["key"].split("/")[0] for r in records}), "spl_n":len(finite)}
    for prefix in ("old_", ""):
        result[prefix+"hits"] = sum(r[prefix+"success"] for r in records)
        result[prefix+"sr"] = result[prefix+"hits"]/n
        result[prefix+"spl"] = statistics.mean(r[prefix+"spl"] for r in finite)
    result["gained"] = sum(r["success"] > r["old_success"] for r in records)
    result["lost"] = sum(r["success"] < r["old_success"] for r in records)
    if phase == "full":
        assert (n, len(finite), result["old_hits"], result["scenes"]) == (1248, 1217, 1088, 42)
    with (OUT / (phase+"-episodes.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (OUT / (phase+"-summary.json")).write_text(json.dumps(result, indent=2))
    print(phase, result, flush=True)


def main():
    freeze = json.loads((E / "frozen/freeze.json").read_bytes())
    for name in ("smoke-ids.txt", "policy-inputs.jsonl"):
        assert hashlib.sha256((E/"frozen"/name).read_bytes()).hexdigest() == freeze["files_sha256"][name]
    pilot = set((E/"frozen/smoke-ids.txt").read_text().splitlines())
    full = {json.loads(s)["key"] for s in (E/"frozen/policy-inputs.jsonl").read_text().splitlines()}
    assert len(pilot)==12 and len(full)==1248 and pilot <= full
    (OUT/"logs").mkdir(exist_ok=True)
    with (OUT/"batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_phase("pilot", pilot)
        run_phase("full", full)


if __name__ == "__main__":
    main()
