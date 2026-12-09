"""Use the locked HSSD Habitat runner and original scores for two frozen classic ObjectNav splits."""
import csv
import fcntl
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
import stop_population as pops

HERE = pops.ROOT
K = pops.E / "matched-hov-stopwatch-v1"
dataset, phase = sys.argv[1:]
assert dataset in ("hssd", "mp3d") and phase in ("pilot", "full")
os.environ["NATIVE_DATA"] = dataset
dst = HERE / "stopwatch" / dataset
parity = os.environ.get("STOP_PARITY_KEY")
if parity:
    assert dataset == "hssd" and phase == "pilot" and parity == "102816036/3"
    dst = HERE / "stopwatch" / "kernel-parity-v1"
dst.mkdir(parents=True, exist_ok=True)
lock = (dst / "backend.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX)
if (dst / (phase + "-metrics.json")).exists():
    sys.exit(0)
sys.path[:0] = [str(K), str(pops.E / "visibility-endpoint-v1"), str(pops.E)]
import stop_eval as legacy
import habitat

def configure(config):
    if dataset == "hssd":
        return legacy.habitat_config(config)
    cfg = habitat.get_config("benchmark/nav/objectnav/objectnav_mp3d.yaml", overrides=[
        "habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.habitat_sim_v0.gpu_device_id=" + os.environ["VIS_GPU"],
        "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.height=360",
        "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.width=640",
        "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.hfov=120",
        "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.position=[0.0,1.31,0.0]"])
    assert cfg.habitat.task.measurements.success.success_distance == .1
    assert cfg.habitat.task.measurements.distance_to_goal.distance_to == "VIEW_POINTS"
    assert cfg.habitat.environment.max_episode_steps == 500
    return cfg

def shared_ref():
    if dataset == "hssd":
        with (pops.E/"official-run/association-ablation-v1/all-episodes.csv").open(encoding="utf-8-sig") as fp:
            return {r["key"]: r["shared_initial_geodesic"] for r in csv.DictReader(fp)}
    # Only used after reset by the independent distance-to-goal audit.
    ref = {}
    for key in pops.keys(dataset,phase):
        r = json.loads((pops.M/"runs/dual"/(key+".json")).read_text())
        ref[key] = str(r["initial"])
    return ref

def summarize(phase):
    keys = [parity] if parity else pops.keys(dataset,phase)
    rows = []
    for key in keys:
        with gzip.open(dst/"stop-runs"/(key+".json.gz"), "rt") as fp:
            r=json.load(fp)
        assert r["key"] == key and 0 < len(r["steps"]) <= 500 and len(r["positions"]) == len(r["steps"])+1
        rows.append(r)
    valid=[r for r in rows if r["spl"] is not None]
    out=dict(episodes=len(rows), success=sum(r["success"] for r in rows),SR=sum(r["success"] for r in rows)/len(rows),
             valid_spl=len(valid),SPL=sum(r["spl"] for r in valid)/len(valid) if valid else None)
    if parity:
        from check_stop_records import stable
        with gzip.open(K/"stop-runs"/(parity+".json.gz"), "rt") as f: reference=json.load(f)
        r=rows[0]
        out["identical_actions_and_text"]=stable(r["steps"])==stable(reference["steps"])
        out["identical_positions"]=r["positions"]==reference["positions"]
        if not out["identical_actions_and_text"] or not out["identical_positions"]:
            (dst/"parity-failed.json").write_text(json.dumps(out))
            raise RuntimeError("Independent action or perception parity check failed")
    (dst/(phase+"-metrics.json")).write_text(json.dumps(out,indent=2))
    print(out,flush=True)

import inspect
code = inspect.getsource(legacy.main)
start = code.index("    phase=sys.argv[1]")
end = code.index("    parent,child=socket.socketpair()",start)
code = code[:start] + """    keys=pops.keys(dataset,phase)
    if parity: keys=[parity]
    if phase=="full":
        assert (D/"stop-pilot-passed.json").is_file()
    dst=D/"stop-runs"
    ref=shared_ref()
""" + code[end:]
def sub(a,b):
    global code
    if code.count(a)!=1:raise RuntimeError("Locked Habitat driver changed: "+a)
    code=code.replace(a,b)
sub('str(D/"stop_actor.py")','str(HERE/"native_stop_actor.py")')
sub('ds,sc,_,_=load_input("val",scene,set())','ds,sc=pops.scene_input(dataset,scene)')
sub('cfg=habitat_config(sc)','cfg=configure(sc)')
sub('    from stop_readout import main as summarize\n','')
if parity: sub('if phase=="pilot":','if False:')
sub('if len(steps)==1 or len(steps)%20==0:', 'if len(steps)==1 or len(steps)%5==0:')
ns=dict(legacy.main.__globals__)
ns.update(D=dst, HERE=HERE, pops=pops, phase=phase, dataset=dataset, parity=parity, configure=configure, shared_ref=shared_ref, summarize=summarize)
exec(compile(code, "<locked-habitat-release-runner>", "exec"), ns)
ns["main"]()

