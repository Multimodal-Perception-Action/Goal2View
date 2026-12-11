"""Exact pruning of MT-EQA mask IoU on this method's own sampled coordinates."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
sys.path.append(str(Path(__file__).resolve().parent.parent/'category-all-standpoints-v1'))
from bounded_view import MTMaximum

def select(viewer,pts,oid,lo,hi,hf,vf):
    # This code uses only projected AABB bounds, the reference rectangle and source mesh.
    # No map, target region or previously computed scores are supplied.
    data=SimpleNamespace(expert=viewer,surface=SimpleNamespace(camera=(1.,hf,vf)),geometry=lambda _: (lo,hi))
    bounds=MTMaximum(data,pts,np.full(len(pts),oid),reuse=False)
    indices=bounds.selectable(np.arange(len(pts)))
    if len(indices)>1:
        # Preserve the original numpy argsort tie behaviour for all inputs.
        ix,full=viewer.choose(pts,oid,lo,hi,hf,vf)
        return int(ix),float(full['scores'][ix]),float(full['yaws'][ix])
    ix=int(indices[0])
    score,yaw=viewer.score(pts[ix],oid,lo,hi,hf,vf)
    assert abs(score-bounds.exact[ix])<1.e-12
    return ix,float(score),float(yaw)
