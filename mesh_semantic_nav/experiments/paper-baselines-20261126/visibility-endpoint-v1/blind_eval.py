"""Preserve published training episode IDs when evaluating a frozen subset.

The Habitat 0.2.5 ObjectNav deserializer numbers a filtered JSON from zero.
Recover the identity from the original rows in the same order and verify pose and category.
"""
import gzip
import json
import sys
import zipfile
import numpy as np
import evaluate

original_loader=evaluate.load_input
def load_input(split,scene,ids):
    if split!="blind":raise ValueError(split)
    ds,cfg,maps,source=original_loader(split,scene,ids)
    with zipfile.ZipFile(evaluate.RELEASE/"hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip") as z:
        raw=json.loads(gzip.decompress(z.read("train/content/"+scene+".json.gz")))
    rows=[r for r in raw["episodes"] if str(r["episode_id"]) in ids]
    assert len(rows)==len(ds.episodes)==len(ids)
    for ep,row in zip(ds.episodes,rows):
        assert ep.scene_id==row["scene_id"] and ep.object_category==row["object_category"]
        assert np.array_equal(ep.start_position,row["start_position"]) and np.array_equal(ep.start_rotation,row["start_rotation"])
        assert ep.goals_key==row["scene_id"]+"_"+row["object_category"]
        ep.episode_id=str(row["episode_id"])
    assert {ep.episode_id for ep in ds.episodes}==ids
    return ds,cfg,maps,source

if __name__=="__main__":
    evaluate.load_input=load_input
    evaluate.run("blind",sys.argv[2])
