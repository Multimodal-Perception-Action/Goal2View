"""Check analytic blockers and target first hits using the real Embree and upstream visibility code."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
import magnum as mn
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sampling import MeshRayBackend,original_functions

def scene_with_planes(planes):
    vertices=[];faces=[];ids=[]
    for x,owner in planes:
        base=len(vertices)
        vertices.extend([[x,-2,-2],[x,3,-2],[x,3,2],[x,-2,2]])
        faces.extend([[base,base+1,base+2],[base,base+2,base+3]])
        ids.extend([owner,owner])
    scene=EmbreeScene()
    geometry=TriangleMesh(scene,np.array(vertices,dtype="f4"),np.array(faces,dtype="i4"))
    return MeshRayBackend(SimpleNamespace(scene=scene,owners=ids,geometry=geometry))

def main():
    check=original_functions()["snap_point_is_occluded"]
    target=mn.Vector3(2.,1.,0.); position=mn.Vector3(0.,0.,0.)
    cases=dict(target_front=([(1.5,7),(2.5,9)],False),
               wall_front=([(1.5,-1),(1.75,7)],True),
               wall_behind=([(2.5,-1)],False))
    report={}
    for name,(planes,expected) in cases.items():
        backend=scene_with_planes(planes)
        result=check(target,position,1.,backend,target_object_ids=[7])
        assert bool(result)==expected
        report[name]=dict(occluded=bool(result),raycasts=backend.calls)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()

