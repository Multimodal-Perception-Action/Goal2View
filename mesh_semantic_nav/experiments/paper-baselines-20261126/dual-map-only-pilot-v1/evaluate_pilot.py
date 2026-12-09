"""Replay current reference actions and run the map-only worker under the original scorer."""
from pathlib import Path
import hashlib
import json
import math
import os
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from world import ROOT, setup, habitat


def finite(x):
    return float(x) if np.isfinite(x) else None


def ask(worker, msg):
    worker.stdin.write(json.dumps(msg, allow_nan=False)+"\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError("map worker closed stream")
    return json.loads(line)


def world_pose(sim):
    state = sim.get_agent(0).get_state()
    q = state.rotation
    f = Rotation.from_quat([q.x,q.y,q.z,q.w]).apply([0,0,-1])
    return np.asarray(state.position, dtype=float), math.atan2(f[2], f[0])


def trial(env, ep, key, action_for):
    env.current_episode = ep
    env.seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1))
    env.reset()
    pos, yaw = world_pose(env.sim)
    assert np.linalg.norm(pos-ep.start_position)<.01
    initial = finite(env.get_metrics()["distance_to_goal"])
    actions, positions, yaws = [], [pos.tolist()], [yaw]
    while not env.episode_over:
        action = action_for(pos,yaw,len(actions))
        env.step(action)
        actions.append(action)
        pos, yaw = world_pose(env.sim)
        positions.append(pos.tolist())
        yaws.append(yaw)
    m = env.get_metrics()
    sr, spl, final = int(m["success"]), finite(m["spl"]), finite(m["distance_to_goal"])
    length = float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
    assert sr == int(actions[-1]=="stop" and final is not None and final<.1)
    if initial is not None and initial>0:
        assert abs(spl-sr*initial/max(initial,length))<1e-4
    return dict(success=sr,spl=spl,initial=initial,final=final,length_m=length,
                actions=actions,positions=positions,yaws=yaws)


def main(dataset, scene):
    ds, cfg, _, _, _, archive = setup(dataset,scene)
    folder = ROOT/"maps"/dataset/scene
    inventory = json.loads((folder/"inventory.json").read_bytes())
    assert all(hashlib.sha256((folder/name).read_bytes()).hexdigest()==row["sha256"] for name,row in inventory.items())
    out = ROOT/"episodes"/dataset/scene
    out.mkdir(exist_ok=True,parents=True)
    stripped = {k:v for k,v in os.environ.items() if k not in {"PYTHONPATH","W","E","RELEASE"}}
    with subprocess.Popen([sys.executable,"-I","-u",str(ROOT/"worker.py"),str(folder)],env=stripped,
                          cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as worker:
        try:
            with habitat.Env(config=cfg,dataset=ds) as env:
                for ep in ds.episodes:
                    key = scene+"/"+ep.episode_id
                    orig = archive/"runs"/(key+".json")
                    rec = json.loads(orig.read_bytes())
                    dest = out/(ep.episode_id+".json")
                    if dest.exists():
                        continue
                    assert rec["category"] == ep.object_category
                    ref = trial(env, ep, key, lambda pos,yaw,k:rec["actions"][k])
                    assert ref["actions"] == rec["actions"] and ref["success"] == rec["success"]
                    assert np.allclose(ref["positions"],rec["positions"],atol=1e-4,rtol=0)
                    assert ref["spl"]==rec["spl"] or abs(ref["spl"]-rec["spl"])<1e-5
                    assert ask(worker,["reset",ep.object_category])=="ready"
                    row = trial(env,ep,key,lambda pos,yaw,k:ask(worker,["act",*pos.tolist(),yaw]))
                    summary = ask(worker,["summary"])
                    assert ref["initial"] == row["initial"]
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(json.dumps(dict(dataset=dataset,key=key,category=ep.object_category,
                                     baseline_sha256=hashlib.sha256(orig.read_bytes()).hexdigest(),
                                     baseline=ref,map_only=row,policy=summary),allow_nan=False))
                    tmp.replace(dest)
                    print(key,ep.object_category,ref["success"],row["success"],summary["reason"],flush=True)
        finally:
            worker.stdin.close()
            worker.wait()
    assert worker.returncode == 0


if __name__ == "__main__":
    main(*sys.argv[1:])
