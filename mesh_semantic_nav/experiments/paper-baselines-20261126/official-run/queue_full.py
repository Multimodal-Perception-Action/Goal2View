"""Consume verified HSSD asset manifests; preserve failed scenes and completed episodes."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from summarize import summarize


def main():
    root = Path(os.environ["E"])
    scripts = root / "official-run"
    runs = scripts / "paired-v1/full"
    runs.mkdir(parents=True, exist_ok=True)
    lock = (runs / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not summarize(root, "pilot", False):
        raise SystemExit("Pilot comparisons incomplete")
    tasks = {}
    for line in (root / "frozen/policy-inputs.jsonl").read_text().splitlines():
        r = json.loads(line)
        tasks.setdefault(r["scene"],set()).add(r["episode"])
    pilots = json.loads((root / "frozen/freeze.json").read_bytes())["smoke_scenes"]
    maps = root / "dual_map/full_semantic_maps_v1"
    failed = set()
    done = set()
    while done | failed != set(tasks):
        ready = []
        for scene in sorted(tasks, key=lambda x: (x not in pilots,x)):
            if scene in done | failed:
                continue
            if all({f.stem for f in (runs / method / scene).glob("*.json")} == tasks[scene]
                   for method in ("official","dual")):
                done.add(scene)
                continue
            ready_marker = root / "full-data-v1/ready" / (scene+".json")
            if scene in pilots:
                assets = root / "pilot-data/scene_datasets/hssd-hab"
            elif ready_marker.is_file():
                assets = root / "full-data-v1/scene_datasets/hssd-hab"
            else:
                continue
            ready.append((scene,assets))
        if not ready:
            if done | failed != set(tasks):
                time.sleep(30)
            continue
        scene, assets = ready[0]
        print("START", scene, str(assets), flush=True)
        command = [sys.executable, str(scripts/"run_full.py"), "--assets", str(assets),
                   "--maps", str(maps), "--scenes", scene, "--gpu", os.environ.get("HSSD_GPU","1")]
        res = subprocess.run(command)
        valid = all({f.stem for f in (runs / m / scene).glob("*.json")} == tasks[scene]
                    for m in ("official","dual"))
        if not valid or res.returncode:
            failed.add(scene)
            print("INCOMPLETE", scene, "see per-method logs", flush=True)
        else:
            done.add(scene)
            print("COMPLETE", scene, len(done), "/", len(tasks), flush=True)
    if failed:
        raise RuntimeError("Incomplete scenes: "+", ".join(sorted(failed)))
    if not summarize(root, "full", True):
        raise RuntimeError("Full scoring audit incomplete")


if __name__ == "__main__":
    main()
