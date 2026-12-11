"""Continue Clio over original HSSD validation episodes as verified assets become available."""
import fcntl
import hashlib
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUN = HERE / "hssd-full-queue-v1"
DATA = REPO / "full-data-v1"


def write(name, value):
    file = RUN / name
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(file)


def verify(scene, selected):
    folder = HERE / "hssd-nav-v1/official-run/paired-v1/full/dual" / scene
    expected = {r["episode"] for r in selected}
    if {f.stem for f in folder.glob("*.json")} != expected:
        raise ValueError("Incomplete or extraneous episode files for " + scene)
    results = []
    for row in selected:
        res = json.loads((folder / (row["episode"] + ".json")).read_text())
        if res["key"] != row["key"] or res["category"] != row["category"] or math.dist(res["positions"][0], row["start_position"]) >= .01:
            raise ValueError("Frozen episode/pose mismatch")
        if len(res["actions"]) + 1 != len(res["positions"]):
            raise ValueError("Trajectory mismatch")
        success = float(res["actions"][-1] == "stop" and res["final_geodesic"] < .1)
        spl = success * res["initial_geodesic"] / max(res["length_m"], res["initial_geodesic"])
        if abs(res["spl"] - spl) > .0001 or res["success"] != success:
            raise ValueError("Incorrect Habitat score")
        results.append(res)
    n = len(results)
    return {"episodes":n, "successes":sum(x["success"] for x in results),
            "spl_sum":sum(x["spl"] for x in results), "first_stop":sum(x["steps"]==1 for x in results),
            "moved":sum(x["length_m"]>1e-5 for x in results)}


def main():
    RUN.mkdir(exist_ok=True)
    lock = open("/tmp/lijingxuan-clio-full-queue-20261126.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    metadata = json.loads((REPO/"frozen/freeze.json").read_text())
    inputs = REPO/"frozen/policy-inputs.jsonl"
    if hashlib.sha256(inputs.read_bytes()).hexdigest() != metadata["files_sha256"][inputs.name]:
        raise ValueError("Input freeze hash changed")
    groups = defaultdict(list)
    for row in map(json.loads, inputs.read_text().splitlines()):
        groups[row["scene"]].append(row)
    if len(groups)!=metadata["scenes"] or sum(map(len,groups.values()))!=metadata["episodes"]:
        raise ValueError("Frozen split count mismatch")
    completed = {}
    failures = {}
    attempts = defaultdict(int)
    scene_order = sorted(groups, key=lambda s:(s not in metadata["smoke_scenes"],s))
    def status(stage, active=None):
        write("status.json",dict(stage=stage, pid=os.getpid(), utc=time.strftime("%FT%TZ",time.gmtime()),
             active_scene=active, expected_scenes=len(groups), expected_episodes=metadata["episodes"],
             scenes=completed, verified_episodes=sum(s["episodes"] for s in completed.values()), failed=failures,
             partial_scores=not(len(completed)==len(groups))))
    while len(completed)<len(groups):
        available = []
        for scene in scene_order:
            if scene in completed or attempts[scene] >= 2:
                continue
            marker = DATA/"ready"/(scene+".json")
            if marker.is_file():
                verified = json.loads(marker.read_text())
                if verified["all_hashes_verified"] and verified["scene"] == scene:
                    available.append(scene)
        if not available:
            if len(completed) + sum(v >= 2 for v in attempts.values()) == len(groups):
                status("incomplete_after_retries")
                return 1
            status("waiting_for_verified_assets")
            time.sleep(40)
            continue
        free = int(subprocess.check_output(["nvidia-smi","--id=1","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
        if free < 6000:
            status("waiting_for_6_GiB_EGL_headroom")
            time.sleep(40)
            continue
        # Give new ready scenes a first attempt before retrying a previous error.
        scene = min(available, key=lambda s:attempts[s])
        attempts[scene] += 1
        status("running", scene)
        try:
            # Resuming after a process restart can verify existing complete trajectories directly.
            saved = HERE/"hssd-nav-v1/official-run/paired-v1/full/dual"/scene
            if len(list(saved.glob("*.json"))) != len(groups[scene]):
                log = RUN / (scene + "-" + str(time.time_ns()) + ".log")
                with log.open("x") as out:
                    subprocess.run(["bash",str(HERE/"run_full_scene.sh"),scene,
                                    str(DATA/"scene_datasets/hssd-hab")],cwd=HERE,stdout=out,stderr=subprocess.STDOUT,check=True)
            completed[scene] = verify(scene, groups[scene])
            failures.pop(scene,None)
            print(scene,completed[scene],flush=True)
        except (OSError,ValueError,subprocess.CalledProcessError) as error:
            failures[scene] = str(error)
            print(scene,repr(error),flush=True)
        status("progress")
    status("completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
