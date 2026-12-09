"""Isolated diagnostic for saved Habitat-Sim traces; scorer-only inputs never reach the policy."""
import argparse
import gzip
import json
from pathlib import Path
import zipfile

import habitat_sim
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path)
    parser.add_argument("traces",type=Path)
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    base=Path(__file__).resolve().parents[1]
    rows=[json.loads(l) for l in args.traces.read_text().splitlines()]
    report=[]
    with zipfile.ZipFile(args.dataset) as z:
        for scene in sorted({r["key"].split("/")[0] for r in rows}):
            doc=json.loads(gzip.decompress(z.read(f"val/content/{scene}.json.gz")))
            episodes={e["episode_id"]:e for e in doc["episodes"]}
            h=base/"pilot-data/scene_datasets/hssd-hab"
            cfg=habitat_sim.SimulatorConfiguration()
            cfg.scene_dataset_config_file=str(h/"hssd-hab.scene_dataset_config.json")
            cfg.scene_id=str(h/"scenes"/(scene+".scene_instance.json"))
            cfg.gpu_device_id=args.gpu;cfg.enable_physics=False;cfg.allow_sliding=False;cfg.load_semantic_mesh=False
            sensor=habitat_sim.CameraSensorSpec();sensor.uuid="diagnostic_depth";sensor.sensor_type=habitat_sim.SensorType.DEPTH;sensor.resolution=[16,16]
            ag=habitat_sim.agent.AgentConfiguration();ag.radius=.18;ag.height=.88;ag.sensor_specifications=[sensor]
            with habitat_sim.Simulator(habitat_sim.Configuration(cfg,[ag])) as sim:
                nav=habitat_sim.NavMeshSettings();nav.set_defaults();nav.agent_radius=.18;nav.agent_height=.88
                assert sim.recompute_navmesh(sim.pathfinder,nav,include_static_objects=True)
                for r in rows:
                    key=r["key"];scene_id,eid=key.split("/")
                    if scene_id!=scene:continue
                    ep=episodes[eid];category=ep["object_category"]
                    assert category==r["category"] and r["actions"][-1]=="STOP"
                    targets=doc["goals_by_category"][f"{scene}_{category}"]
                    endpts=np.asarray([v["agent_state"]["position"] for g in targets for v in g["view_points"]],np.float32)
                    geo=[]
                    for p in (r["trajectory"][0],r["trajectory"][-1]):
                        qry=habitat_sim.MultiGoalShortestPath();qry.requested_start=np.asarray(p,np.float32);qry.requested_ends=endpts
                        ok=sim.pathfinder.find_path(qry)
                        geo.append(float(qry.geodesic_distance) if ok else None)
                    if geo[0] is None or geo[0]<=0:raise ValueError((key,"unreachable initial reference",geo))
                    hit=geo[1] is not None and geo[1]<.1
                    report.append(dict(key=key,initial_geodesic_m=geo[0],final_geodesic_m=geo[1],moved_m=r["metres"],
                                       stopped=r["actions"][-1]=="STOP",hit=int(hit),spl=int(hit)*geo[0]/max(geo[0],r["metres"])))
    summary={"diagnostic_only":True,"sim_version":habitat_sim.__version__,"tasks":len(report),
             "sr":np.mean([r["hit"] for r in report]),"spl":np.mean([r["spl"] for r in report]),"episodes":report}
    with args.out.open("x") as f:json.dump(summary,f,indent=2,allow_nan=False)
    print("DIAGNOSTIC",summary["tasks"],summary["sr"],summary["spl"],flush=True)


if __name__=="__main__":main()
