"""HSSD RGB-D adapter for the authors' LSeg dense features and VLMaps category scoring."""
import argparse
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import label, generate_binary_structure
from common import HERE, CATEGORIES, frames, scenes, save_footprints, backproject

VL=Path("/amax/lijingxuan/glmap-runtime/vlmaps-original-20261109")
sys.path[:0]=[str(VL), str(VL/"repo")]
from runtime_compat import install_model_compatibility
install_model_compatibility(VL)
import torch
import clip
from vlmaps.map.vlmap_builder import VLMapBuilder
from vlmaps.utils.lseg_utils import get_lseg_feat
from vlmaps.utils.clip_utils import get_lseg_score

def build(scene, net, bundle, query_matrix):
    transform,crop,base,mu,sd=bundle
    positions=[]; evidence=[]
    for frame in frames(scene):
        rgb=frame["rgb"]; depth=frame["depth"]
        feat=get_lseg_feat(net,rgb,["example"],transform,"cuda",crop,base,mu,sd)[0]
        rr,cc=np.nonzero((depth>=.1)&(depth<=6.))
        xyz,pc=backproject(frame,rr,cc)
        # Exactly linear VLMaps prompt scores. Projection commutes with weighted voxel averaging.
        fr=np.minimum((rr+.5)*feat.shape[1]/depth.shape[0],feat.shape[1]-1).astype(int)
        fc=np.minimum((cc+.5)*feat.shape[2]/depth.shape[1],feat.shape[2]-1).astype(int)
        alpha=np.exp(-np.square(pc).sum(1)/(2*.6))
        scores=feat[:,fr,fc].T@query_matrix
        positions.append(np.floor(xyz/.05).astype(np.int32))
        evidence.append(scores*alpha[:,None])
    cells,inv=np.unique(np.vstack(positions),axis=0,return_inverse=True)
    raw=np.vstack(evidence); sums=np.zeros((len(cells),raw.shape[1]),dtype=np.float64)
    np.add.at(sums,inv,raw); pred=sums.argmax(1)
    groups=[]
    for i,name in enumerate(CATEGORIES):
        q=cells[pred==i]
        if not len(q): continue
        lo=q.min(0); idx=q-lo
        grid=np.zeros(idx.max(0)+1,bool); grid[tuple(idx.T)]=True
        labels,count=label(grid,structure=generate_binary_structure(3,2))
        assigned=labels[tuple(idx.T)]
        for j in np.flatnonzero(np.bincount(assigned)>=4):
            a=q[assigned==j]
            if len(a):groups.append((name,(a+.5)*.05,{"surface_voxels":len(a)}))
    save_footprints("vlmaps",scene,groups,.05,dict(frames=16,source="VLMapBuilder._init_lseg, get_lseg_feat, get_lseg_score",projection="pinhole world 5cm voxels, radial weights",observed_voxels=len(cells),backgrounds=BACKGROUND))

BACKGROUND=["floor","wall","ceiling","table","cabinet","door","window","lamp","shelf","picture","counter"]
if __name__=="__main__":
    args=argparse.ArgumentParser();args.add_argument("split",choices=["pilot","full"]);split=args.parse_args().split
    torch.set_num_threads(2)
    mapper=VLMapBuilder.__new__(VLMapBuilder)
    net,*bundle=mapper._init_lseg()
    clip_model,_=clip.load("ViT-B/32",device="cuda"); clip_model.eval()
    words=[{"potted_plant":"potted plant","tv":"television"}.get(x,x) for x in CATEGORIES]+BACKGROUND
    # Passing the identity obtains the exact frozen linear map of the official scorer.
    qmat=get_lseg_score(clip_model,words,np.eye(mapper.clip_feat_dim,dtype=np.float32),mapper.clip_feat_dim,use_multiple_templates=True,add_other=True)
    with torch.inference_mode():
        for scene in scenes(split):
            if not (HERE/"maps/vlmaps"/(scene+".json")).is_file(): build(scene,net,bundle,qmat)
