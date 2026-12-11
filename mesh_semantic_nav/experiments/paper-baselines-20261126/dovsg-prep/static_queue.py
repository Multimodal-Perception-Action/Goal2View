"""Gateing and coverage for the independent DovSG map plus shared HSSD navigation."""
import fcntl
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from static_hssd import save_json

HERE = Path(os.environ["DOVSG_E"])
ROOT = HERE.parent
WORK = HERE/"hssd-nav-v1"
FRAMES = ROOT/"clio-batch/hssd-frames-v1"
PY = os.environ["DOVSG_PY"]


def read(path):
    return json.loads(path.read_text())


def stage(name, **info):
    save_json(WORK/"queue.json", dict(stage=name, updated=time.time(), **info))


def wait_gpu(scene):
    stable = 0
    while stable < 2:
        text = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-gpu=uuid,memory.free",
                                        "--format=csv,noheader,nounits"], text=True)
        uuid, free = [s.strip() for s in text.split(",")]
        stable = stable + 1 if int(free) >= 14336 else 0
        stage("checking_gpu1", scene=scene, free_mib=int(free), successive=stable)
        if stable < 2:
            time.sleep(15)
    return uuid


def invoke(args, name, env=None):
    log = WORK/(name + "-" + str(time.time_ns()) + ".log")
    with log.open("x") as handle:
        subprocess.run(args, check=True, env=env, cwd=os.environ["DOVSG_W"], stdout=handle,
                       stderr=subprocess.STDOUT)


def run_scene(scene, split):
    mfile = WORK/"semantic_maps"/(scene+".json")
    if not mfile.is_file():
        if not (WORK/"scenes"/scene/"recorder-source.json").is_file():
            invoke([PY, str(HERE/"static_hssd.py"), "prepare", scene, "--frames", str(FRAMES),
                    "--out", str(WORK)], scene+"-recorder")
        uuid = wait_gpu(scene)
        stage("native_map_and_query", scene=scene)
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid,
                   TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", HUGGINGFACE_HUB_OFFLINE="1")
        invoke([PY, "-u", str(HERE/"static_hssd.py"), "map", scene, "--frames",str(FRAMES),"--out",str(WORK)],
               scene+"-native", env)
    meta = read(mfile)
    npz = mfile.with_suffix(".npz")
    if hashlib.sha256(npz.read_bytes()).hexdigest() != meta["npz_sha256"]:
        raise ValueError("DovSG map file changed: " + scene)
    with np.load(npz, allow_pickle=False) as files:
        for ent in meta["entities"]:
            if not files[str(ent["node_id"])].any():
                raise ValueError("Unexpected empty footprint")
    wait_gpu(scene)
    stage("native_habitat_navigation", split=split, scene=scene)
    invoke(["bash",str(HERE/"run_shared_nav.sh"),scene,split],scene+"-"+split)


def audit(scene, rows, split):
    found = []
    source = WORK/"official-run/paired-v1"/split/"dual"/scene
    valid = list(rows)
    if split=="full":
        audit = ROOT/"official-run/input-audit"/scene/"benchmark-static.json"
        if audit.is_file():
            results = read(audit)
            if {r["id"] for r in results} != {r["episode"] for r in rows}:
                raise ValueError("Pre-action coverage mismatch")
            excluded = {r["id"] for r in results if r["runtime"] is None or r["runtime"]<=0}
            valid = [r for r in valid if r["episode"] not in excluded]
    for row in valid:
        step = read(source/(row["episode"]+".json"))
        if step["key"] != row["key"] or step["category"] != row["category"] or math.dist(step["positions"][0], row["start_position"]) >= .01:
            raise ValueError("Goal/start frozen identity changed")
        if len(step["actions"])+1 != len(step["positions"]):
            raise ValueError("Inconsistent trace length")
        hit = int(step["last_action"]=="stop" and step["final_geodesic"]<.1)
        spl = hit*step["initial_geodesic"]/max(step["initial_geodesic"],step["length_m"])
        if hit != step["success"] or abs(spl-step["spl"])>1e-4:
            raise ValueError("Original score mismatch")
        found.append(step)
    return dict(total=len(rows), finite=len(found), hits=sum(int(s["success"]) for s in found),
                moved=sum(s["length_m"]>1e-5 for s in found), spl_sum=sum(s["spl"] for s in found))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK/"queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gate = HERE/"semantic-gate.json"
    second = HERE/"retrieval-holdout.json"
    while not (gate.is_file() and read(gate)["stage"]=="finished_single_smoke") and not (second.is_file() and read(second)["stage"]=="passed_navigation_query"):
        current = read(gate)["stage"] if gate.is_file() else "pending"
        stage("waiting_for_native_dynamic_smoke", native_stage=current)
        time.sleep(25)
    freeze = read(ROOT/"frozen/freeze.json")
    data = ROOT/"frozen/policy-inputs.jsonl"
    keys = ROOT/"frozen/smoke-ids.txt"
    for file in (data,keys):
        if hashlib.sha256(file.read_bytes()).hexdigest()!=freeze["files_sha256"][file.name]:
            raise ValueError("Frozen inputs changed")
    original = [json.loads(s) for s in data.read_text().splitlines()]
    selected = set(keys.read_text().splitlines())
    pilot = {}
    for scene in freeze["smoke_scenes"]:
        run_scene(scene, "pilot")
        pilot[scene]=audit(scene,[r for r in original if r["scene"]==scene and r["key"] in selected],"pilot")
    total = sum(x["finite"] for x in pilot.values())
    hits = sum(x["hits"] for x in pilot.values())
    moved = sum(x["moved"] for x in pilot.values())
    if total != 12:
        raise ValueError("Expected 12 finite frozen pilot scores")
    save_json(WORK/"summary.json",dict(method="DovSG native objects + shared planning and Habitat scoring",scenes=pilot,
                                      episodes=total,sr=hits/total,spl=sum(x["spl_sum"] for x in pilot.values())/total))
    if hits==0 or moved==0:
        stage("pilot_completed_expansion_withheld",reason="No verified native success with executed movement",scenes=pilot)
        return
    done = {}
    groups = {scene:[r for r in original if r["scene"]==scene] for scene in sorted({r["scene"] for r in original})}
    while len(done)!=len(groups):
        for scene,rows in groups.items():
            marker = ROOT/"full-data-v1/ready"/(scene+".json")
            if scene in done or not marker.is_file() or not (FRAMES/scene/"manifest.json").is_file():
                continue
            if not read(marker)["all_hashes_verified"]:
                continue
            run_scene(scene,"full")
            done[scene]=audit(scene,rows,"full")
            save_json(WORK/"full-coverage.json",done)
        if len(done)!=len(groups):
            stage("waiting_for_common_assets_or_views",completed=len(done), expected=len(groups))
            time.sleep(40)
    stage("completed_common_evaluation", scenes=done)


if __name__=="__main__":
    try:
        main()
    except BlockingIOError:
        raise SystemExit("A DovSG HSSD queue is already active")
    except Exception as exc:
        stage("failed",error=repr(exc))
        raise
