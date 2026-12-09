"""Drive Habitat 0.2.5 on the frozen native HSSD split and record reach vs STOP."""
from pathlib import Path
import os
import sys
import socket
import subprocess
import gzip
import json
import math
import hashlib
import time
import csv
import numpy as np

D=Path(__file__).resolve().parent
E=D.parent
sys.path[:0]=[str(E/"visibility-endpoint-v1"),str(E/"visibility-endpoint-v1/ray-deps"),str(E)]
from evaluate import load_input, finite
import habitat
import habitat_sim

def habitat_config(sc):
    cfg=habitat.get_config("benchmark/nav/objectnav/hssd-200_objectnav_hssd-hab.yaml",overrides=[
        "habitat.simulator.navmesh_include_static_objects=true","habitat.environment.iterator_options.shuffle=false",
        "habitat.simulator.scene_dataset="+str(sc),"habitat.simulator.habitat_sim_v0.gpu_device_id="+os.environ["VIS_GPU"],
        "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.height=360",
        "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.width=640",
        "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.hfov=120",
        "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.position=[0.0,1.31,0.0]"])
    assert habitat_sim.__version__=="0.2.5" and cfg.habitat.task.measurements.success.success_distance==.1
    assert cfg.habitat.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS" and cfg.habitat.environment.max_episode_steps==500
    return cfg

def main():
    phase=sys.argv[1]
    if phase=="pilot":
        keys=(E/"frozen/smoke-ids.txt").read_text().splitlines()
        assert len(keys)==12
    else:
        assert phase=="full" and (D/"stop-pilot-passed.json").is_file()
        with (E/"external-four-v1/results/paired-1248.csv").open(encoding="utf-8-sig") as f:
            keys=[r["key"] for r in csv.DictReader(f)]
        assert len(keys)==len(set(keys))==1248
    dst=D/"stop-runs"
    with (E/"official-run/association-ablation-v1/all-episodes.csv").open(encoding="utf-8-sig") as handle:
        ref={r["key"]:r["shared_initial_geodesic"] for r in csv.DictReader(handle)}
    parent,child=socket.socketpair()
    venv=Path(os.environ["W"])/"matched-stopwatch-py312"
    modelenv={k:v for k,v in os.environ.items() if k not in ("LD_LIBRARY_PATH","PYTHONPATH","PYTHONHOME")}
    primary=int(os.environ["STOP_GPU"])
    listing=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
    free={int(a):int(b) for a,b in (line.split(",") for line in listing.splitlines())}
    devices=[primary]
    spare=max((i for i in free if i!=primary),key=free.get,default=None)
    if "STOP_POLICY_GPU" in os.environ:
        selected=int(os.environ["STOP_POLICY_GPU"])
        if selected!=primary:
            devices.append(selected)
    elif free[primary]<36000 and spare is not None and free[spare]>=18500:
        # Separate released networks only. Their interface is the same text-derived
        # observation; the six-class simulator and the physical actions are identical.
        devices.append(spare)
    print("MODEL_PLACEMENT", devices, [free[i] for i in devices], flush=True)
    modelenv.update(CUDA_VISIBLE_DEVICES=",".join(map(str,devices)),TOKENIZERS_PARALLELISM="false",
                    HF_HUB_OFFLINE="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    with subprocess.Popen([str(venv/"bin/python"),"-u",str(D/"stop_actor.py"),str(child.fileno())],
                          env=modelenv,pass_fds=(child.fileno(),)) as actor:
        child.close()
        with parent, parent.makefile("rwb") as stream:
            def send(msg,body=b""):
                stream.write(json.dumps(msg).encode()+b"\n")
                stream.write(body)
                stream.flush()
            def receive():
                line=stream.readline()
                if not line:raise RuntimeError("model process closed stream, inspect stderr")
                return json.loads(line)
            assert receive()["ready"]
            for scene in sorted({k.split("/")[0] for k in keys}):
                episodes={k for k in keys if k.startswith(scene+"/") and not (dst/(k+".json.gz")).exists()}
                if not episodes:continue
                ds,sc,_,_=load_input("val",scene,set())
                cfg=habitat_config(sc)
                with habitat.Env(config=cfg,dataset=ds) as env:
                    for ep in ds.episodes:
                        key=scene+"/"+ep.episode_id
                        if key not in episodes:continue
                        dest=dst/(key+".json.gz")
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
                        env.current_episode=ep
                        env.seed(seed)
                        obs=env.reset()
                        send({"type":"reset","category":ep.object_category})
                        canonical=receive()["canonical"]
                        pos=np.asarray(env.sim.get_agent_state().position)
                        assert np.linalg.norm(pos-ep.start_position)<.01
                        start=finite(env.get_metrics()["distance_to_goal"])
                        assert (start is None and not ref[key]) or (start is not None and abs(float(ref[key])-start)<1e-4)
                        first=0 if start is not None and start<.1 else None
                        disp=length=0.
                        trajectory=[pos.tolist()]
                        steps=[]
                        while not env.episode_over:
                            rgb=obs["rgb"][:,:,:3]
                            assert rgb.shape==(360,640,3) and rgb.dtype==np.uint8
                            send({"type":"rgb","displacement":disp},np.ascontiguousarray(rgb).tobytes())
                            out=receive()
                            action=["stop","move_forward","turn_left","turn_right"][out["action"]]
                            obs=env.step(action)
                            nxt=np.asarray(env.sim.get_agent_state().position)
                            disp=float(np.linalg.norm((nxt-pos)[[0,2]]))
                            length+=float(np.linalg.norm(nxt-pos))
                            pos=nxt
                            trajectory.append(pos.tolist())
                            steps.append(out)
                            final=finite(env.get_metrics()["distance_to_goal"])
                            if first is None and final is not None and final<.1:first=len(steps)
                            if len(steps)==1 or len(steps)%20==0:print("STEP",key,len(steps),round(out["seconds"],2),flush=True)
                        metrics=env.get_metrics()
                        success=int(metrics["success"])
                        spl=finite(metrics["spl"])
                        assert success==int(action=="stop" and final is not None and final<.1)
                        assert (spl is None and start is None) or abs(spl-success*start/max(start,length,1e-9))<1e-4
                        record=dict(key=key,seed=seed,category=ep.object_category,canonical=canonical,first_entry=first,success=success,
                                    initial=start,final=final,spl=spl,length_m=length,steps=steps,positions=trajectory)
                        tmp=dest.with_suffix(".partial")
                        with gzip.open(tmp,"wt") as fp:json.dump(record,fp,allow_nan=False)
                        tmp.replace(dest)
                        print("DONE",key,success,spl,"entered",first,flush=True)
            send({"type":"end"})
        if actor.wait()!=0:raise RuntimeError("model process failed")
    if phase=="pilot":
        rows=[]
        for k in keys:
            with gzip.open(dst/(k+".json.gz"),"rt") as fp:rows.append(json.load(fp))
        if not all(len(r["steps"])>0 and len(r["positions"])==len(r["steps"])+1 for r in rows):raise ValueError("incomplete traces")
        if not any(r["length_m"]>.1 for r in rows):raise ValueError("pilot showed no navigation")
        if any(r["category"] is None or any(not s["text"] for s in r["steps"]) for r in rows):
            raise ValueError("missing real model groundings")
        (D/"stop-pilot-passed.json").write_text(json.dumps({"episodes":12,"success":sum(r["success"] for r in rows)}))
    from stop_readout import main as summarize
    summarize(phase)
    print("PASS",phase,len(keys),flush=True)

if __name__=="__main__":main()

