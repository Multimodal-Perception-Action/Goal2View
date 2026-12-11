"""Headless action and map preflight on frozen public inputs. No scoring references."""
import argparse
import collections
import json
from pathlib import Path
import sys
import time
import traceback
import habitat_sim
import numpy as np
from habitat_sim.utils.common import quat_from_coeffs
from hssd_policy import DualMapPolicy


def main():
    base=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--max-actions",type=int,default=500)
    parser.add_argument("--gpu",type=int,default=None,help="EGL device for native geometry loading; the policy never reads the sensor")
    args=parser.parse_args()
    inputs=[json.loads(s) for s in (base/"frozen/policy-inputs.jsonl").read_text().splitlines()]
    smoke=set((base/"frozen/smoke-ids.txt").read_text().splitlines())
    tasks=[s for s in inputs if s["key"] in smoke]
    records=[]
    with args.out.open("x") as log:
        for scene in sorted({s["scene"] for s in tasks}):
            h=base/"pilot-data/scene_datasets/hssd-hab"
            cfg=habitat_sim.SimulatorConfiguration()
            cfg.scene_dataset_config_file=str(h/"hssd-hab.scene_dataset_config.json")
            cfg.scene_id=str(h/"scenes"/(scene+".scene_instance.json"))
            cfg.create_renderer=args.gpu is not None;cfg.enable_physics=False;cfg.allow_sliding=False
            cfg.load_semantic_mesh=False
            ag_cfg=habitat_sim.agent.AgentConfiguration()
            ag_cfg.height=.88;ag_cfg.radius=.18;ag_cfg.sensor_specifications=[]
            if args.gpu is not None:
                cfg.gpu_device_id=args.gpu
                cam=habitat_sim.CameraSensorSpec();cam.uuid="preflight_depth";cam.sensor_type=habitat_sim.SensorType.DEPTH
                cam.resolution=[16,16];ag_cfg.sensor_specifications=[cam]
            ag_cfg.action_space={a:habitat_sim.agent.ActionSpec(a,habitat_sim.agent.ActuationSpec(amount=d)) for a,d in (("move_forward",.25),("turn_left",30),("turn_right",30))}
            with habitat_sim.Simulator(habitat_sim.Configuration(cfg,[ag_cfg])) as sim:
                nav=habitat_sim.NavMeshSettings();nav.set_defaults()
                nav.agent_radius=.18;nav.agent_height=.88
                if hasattr(nav,"include_static_objects"):nav.include_static_objects=True
                try:built=sim.recompute_navmesh(sim.pathfinder,nav,include_static_objects=True)
                except TypeError:built=sim.recompute_navmesh(sim.pathfinder,nav)
                if not built:raise ValueError("NavMesh rebuild failed")
                agent=sim.get_agent(0)
                print(scene,"built NavMesh",sim.pathfinder.navigable_area,flush=True)
                for task in (s for s in tasks if s["scene"]==scene):
                    st=habitat_sim.AgentState();st.position=np.array(task["start_position"],np.float32);st.rotation=quat_from_coeffs(np.array(task["start_rotation"],float))
                    agent.set_state(st);policy=DualMapPolicy(sim,scene,task["category"],step_m=.25,turn_deg=30.)
                    actions=[];trajectory=[np.asarray(agent.get_state().position).tolist()]
                    t0=time.monotonic()
                    for i in range(args.max_actions):
                        a=policy.act();actions.append(a)
                        if a=="STOP":break
                        agent.act(a.lower());trajectory.append(np.asarray(agent.get_state().position).tolist())
                    walked=float(np.linalg.norm(np.diff(np.array(trajectory),axis=0),axis=1).sum())
                    data=dict(key=task["key"],category=task["category"],actions=actions,trajectory=trajectory,
                              reason=policy.stop_reason,plan_trace=policy.trace,snapshot=policy.last_snapshot,metres=walked,
                              planning_and_execution_seconds=time.monotonic()-t0,
                              simulator=str(habitat_sim.__version__),renderer=cfg.create_renderer,stage="controller-only-no-score")
                    log.write(json.dumps(data)+"\n");log.flush()
                    print(data["key"],len(actions),policy.stop_reason,round(walked,2),flush=True)


if __name__=="__main__":main()
