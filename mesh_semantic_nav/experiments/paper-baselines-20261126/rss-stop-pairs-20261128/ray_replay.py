"""Replay the first divergent camera ray query from archived poses, actions and source assets."""
import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path.insert(0, str(E / "known-mesh-external-v1"))
from run_scene import inputs

dataset = sys.argv[1]
by_scene = defaultdict(list)
with (HERE / "results/changed-outcomes.csv").open() as f:
    for row in csv.DictReader(f):
        if row["dataset"] == dataset and row["protocol"] == "capped" and row["directly_tested_stop"] == "1":
            by_scene[row["key"].split("/")[0]].append(row)
dest = HERE / "results" / ("ray-replay-" + dataset + ".csv")
with dest.open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["dataset","source","key","outcome","step","instance","visible_samples","surface_samples","yaw_radians"])
    for scene, rows in sorted(by_scene.items()):
        ids = sorted({r["key"].split("/")[1] for r in rows})
        ds, cfg, _, camera, (rays, _, _) = inputs(dataset, scene, ids)
        episodes = {str(ep.episode_id): ep for ep in ds.episodes}
        eye, hfov, vfov = camera
        turn = math.radians(cfg.habitat.simulator.turn_angle)
        for row in rows:
            ep = episodes[row["key"].split("/")[1]]
            data = json.loads(gzip.decompress((E / row["archive_file"]).read_bytes()))
            off = data["methods"]["A" if row["source"] == "habitat" else "C"]
            k = int(row["first_difference_step"])
            fwd = Rotation.from_quat(ep.start_rotation).apply([0.,0.,-1.])
            yaw = math.atan2(fwd[2],fwd[0]) + turn * (off["actions"][:k].count(3) - off["actions"][:k].count(2))
            yaw = math.atan2(math.sin(yaw),math.cos(yaw))
            pos = np.array(off["positions"][k],dtype=float)
            pos[1] += eye
            owner = int(row["off_stop_owner"])
            score,_ = rays.measure(pos,owner,yaw,hfov,vfov)
            visible = round(48 * float(score[0]))
            writer.writerow([dataset,row["source"],row["key"],row["classification"],k,owner,visible,48,yaw])
        out.flush()
        print(dataset,scene,len(rows),flush=True)
