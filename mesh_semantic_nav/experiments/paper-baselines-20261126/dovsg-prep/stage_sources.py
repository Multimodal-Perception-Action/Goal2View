"""Stage pinned upstream source trees and verified existing weight links for map-only DovSG."""
import concurrent.futures
import json
import os
from pathlib import Path, PurePosixPath
import tarfile

import requests


root=Path(__file__).resolve().parent
work=Path("/amax/lijingxuan/glmap-runtime/dovsg-hssd-20261126")
spec=json.loads((root/"official-semantic-assets.json").read_bytes())
commits={p.split("/")[-1]:sha for p,sha in spec["source"]}
repos={"GroundingDINO":"IDEA-Research/GroundingDINO","segment-anything-2":"facebookresearch/segment-anything-2",
       "recognize-anything":"xinyu1205/recognize-anything","LightGlue":"cvg/LightGlue","pytorch3d":"facebookresearch/pytorch3d"}
links={
    "CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin":("old-clip.sha256","9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4"),
    "GroundingDINO/groundingdino_swint_ogc.pth":("old-grounding.sha256","3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799")}


def link(path,source):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.is_symlink(): path.symlink_to(source)
    if path.resolve()!=source.resolve():raise RuntimeError(f"Existing link mismatch {path}")


def stage(name):
    commit=commits[name]
    dest=work/"pinned-source"/name
    marker=dest/".source-commit"
    if marker.is_file() and marker.read_text()==commit:return name
    base=work/"pinned-source";base.mkdir(parents=True,exist_ok=True)
    path=base/(name+".tar.gz")
    with requests.get("https://codeload.github.com/"+repos[name]+"/tar.gz/"+commit,timeout=(10,60),stream=True) as r:
        r.raise_for_status()
        with path.open("wb") as f:
            for chunk in r.iter_content(1024*1024):f.write(chunk)
    with tarfile.open(path) as t:
        for m in t:
            key=PurePosixPath(m.name)
            if key.is_absolute() or ".." in key.parts:raise ValueError(m.name)
            if not m.isfile():continue
            destfile=dest.joinpath(*key.parts[1:])
            destfile.parent.mkdir(exist_ok=True,parents=True)
            with t.extractfile(m) as src,destfile.open("wb") as dst:
                while b:=src.read(1024*1024): dst.write(b)
    marker.write_text(commit)
    return name


if __name__=="__main__":
    store=work/"checkpoints"
    downloads=root/"semantic-checkpoints"
    for group in ("recognize_anything","segment-anything-2","bert-base-uncased"):
        link(store/group,downloads/group)
    for rel,(evidence,expected) in links.items():
        got,existing=(root/evidence).read_text().strip().split(None,1)
        if got!=expected:raise ValueError(f"Wrong digest in {evidence}")
        link(store/rel,Path(existing))
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for k in pool.map(stage,repos):print("staged",k,commits[k],flush=True)
    link(store/"GroundingDINO/GroundingDINO_SwinT_OGC.py",work/"pinned-source/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py")
