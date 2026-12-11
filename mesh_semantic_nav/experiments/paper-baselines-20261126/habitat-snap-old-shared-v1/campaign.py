"""Gate the full frozen cohort on paired pilot replays and summarize official scores."""
import csv
import fcntl
import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
ARCHIVE = E / "external-full-dual-transfer-v1"
TASKS = json.loads((ARCHIVE / "protocol.json").read_bytes())["tasks"]


def measure(stage):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    summary = []
    with (out / (stage + "-episodes.csv")).open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(("dataset","episode","candidate_digest","candidates","initial","success","spl","new_success","new_spl","actions","actual_length_m","reason"))
        for ds in ("hssd", "mp3d"):
            outcomes = []
            for scene, ids in TASKS[ds][stage].items():
                for i in ids:
                    key = scene + "/" + i
                    with gzip.open(ROOT / "runs" / ds / (key+".json.gz")) as f:
                        old = json.load(f)
                    with gzip.open(ARCHIVE / "runs/habitat_snap" / ds / (key+".json.gz")) as f:
                        new = json.load(f)
                    assert old["key"] == new["key"] == key and old["digest"] == new["digest"]
                    assert old["initial"] == new["initial"] and old["count"] == new["count"]
                    assert (old["spl"] is None) == (new["spl"] is None)
                    if stage == "pilot":
                        assert old["pilot_new_replay_verified"]
                    w.writerow((ds,key,old["digest"],old["count"],old["initial"],old["success"],old["spl"],new["success"],new["spl"],len(old["actions"]),old["length_m"],old["reason"]))
                    outcomes.append((old["success"],old["spl"],new["success"],new["spl"]))
            n = len(outcomes)
            spl = [a[1] for a in outcomes if a[1] is not None]
            assert n == (12 if stage == "pilot" else {"hssd":1248,"mp3d":2195}[ds])
            if stage == "full":
                assert len(spl) == {"hssd":1217,"mp3d":2195}[ds]
            summary.append(dict(dataset=ds, n=n, hits=sum(a[0] for a in outcomes), sr=mean(a[0] for a in outcomes),
                                spl=mean(spl), spl_n=len(spl), new_gains=sum(a[2]>a[0] for a in outcomes),
                                new_losses=sum(a[2]<a[0] for a in outcomes)))
    (out / (stage+"-summary.json")).write_text(json.dumps(summary, indent=2))
    print(stage, summary, flush=True)


def scene_job(job):
    stage, ds, scene, part, stride = job
    log = ROOT / "logs" / stage / ds / (scene + "-" + str(part) + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        subprocess.run(["bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),str(ROOT/"rollout.py"),stage,ds,scene,str(part),str(stride)],
                       stdout=stream,stderr=subprocess.STDOUT,check=True)


def run():
    for stage in ("pilot","full"):
        jobs = []
        for ds in ("mp3d","hssd"):
            for scene, ids in TASKS[ds][stage].items():
                stride = (len(ids) + 49) // 50
                for i in range(stride):
                    jobs.append((stage,ds,scene,i,stride))
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(scene_job,jobs))
        measure(stage)


if __name__ == "__main__":
    with (ROOT/"campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
