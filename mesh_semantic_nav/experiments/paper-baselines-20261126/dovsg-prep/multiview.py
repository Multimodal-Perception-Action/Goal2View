"""Fixed-baseline multiview RGB-D for the two already frozen HSSD removal events."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d

import render_pairs as sensor


def main(release, events, output):
    # Real image parallax from translated cameras. The original raycaster is reused at VGA.
    width, height = 640, 480
    sensor.WIDTH, sensor.HEIGHT = width, height
    sensor.K = np.array([[width/2,0,(width-1)/2],[0,width/2,(height-1)/2],[0,0,1.]])
    row, col = np.indices((height,width))
    sensor.CAMERA_RAYS = np.stack(((col-sensor.K[0,2])/sensor.K[0,0],
                                   (row-sensor.K[1,2])/sensor.K[1,1],np.ones_like(row)),axis=-1)
    z_up = np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1.]])
    categories = {r["id"]:r["main_category"] for r in csv.DictReader(
        (release/"hssd/habitat/semantics/objects.csv").open(encoding="utf8"))}
    output.mkdir(exist_ok=True,parents=True)
    for event in sorted(events.glob("*/event.json")):
        info = json.loads(event.read_bytes())
        scene = info["scene"]
        with np.load(event.parent/"observations.npz",allow_pickle=False) as z:
            anchor = z["pose"]
        mesh = sensor.Mesh(release/"hssd/assembled/scenes"/(scene+".glb"),categories)
        baseline = mesh.raycaster(anchor[:3,3])
        changed = mesh.raycaster(anchor[:3,3],skip=info["instance_node"])
        out = output/scene
        scores = out/"scorer-only"
        scores.mkdir(parents=True,exist_ok=True)
        manifest = []
        for phase, offsets in (("initial",(-.30,-.15,0.,.15,.30)),("update",(-.08,.08))):
            for idx,offset in enumerate(offsets):
                pose=anchor.copy()
                pose[:3,3]+=offset*pose[:3,0]
                if offset:
                    ray=np.r_[anchor[:3,3],np.sign(offset)*anchor[:3,0]][None].astype(np.float32)
                    dist=baseline[0].cast_rays(o3d.core.Tensor(ray),nthreads=1)["t_hit"].numpy()[0]
                    if dist<=abs(offset)+.02:
                        manifest.append(dict(phase=phase,lateral_m=offset,skipped="camera translation hits source mesh"))
                        continue
                rgb,depth,owner=mesh.render(baseline,pose,True)
                target=owner==info["instance_node"]
                if phase=="initial": names=("initial",)
                else:names=("unchanged","removed")
                for name in names:
                    if name=="removed":
                        image,d,_=mesh.render(changed,pose,True)
                    else:
                        image,d=rgb,depth
                    path=out/name/(str(idx)+".npz")
                    path.parent.mkdir(exist_ok=True)
                    np.savez_compressed(path,rgb=image,depth=d,K=sensor.K,pose=z_up@pose)
                    record=dict(phase=name,lateral_m=offset,path=path.relative_to(out).as_posix(),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                    np.savez_compressed(scores/(name+"-"+str(idx)+".npz"),previous_chair_pixels=target)
                    record["visible_source_chair_pixels"]=int(target.sum())
                    manifest.append(record)
        support=sum(r["phase"]=="initial" and r.get("visible_source_chair_pixels",0)>=64 for r in manifest)
        m=dict(scene=scene,original_episode=info["episode_key"],format="registered OpenCV camera-to-world, floor Z-up, metres, 640 x 480",
               initial_views_with_visible_chair=support,minimum_native_detection_count=3,
               notes="Five planned initial camera centres and two separate update centres; source visibility verifies support, learned instance association is unverified.",
               source_world_to_zup=z_up.tolist(),frames=manifest)
        (out/"manifest.json").write_text(json.dumps(m,indent=2))
        print(scene,support,"initial source-visible views,",sum(r["phase"]=="removed" for r in manifest),"update views",flush=True)
        del baseline,changed,mesh


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("release","events","output"):p.add_argument(arg,type=Path)
    a=p.parse_args()
    main(a.release,a.events,a.output)
