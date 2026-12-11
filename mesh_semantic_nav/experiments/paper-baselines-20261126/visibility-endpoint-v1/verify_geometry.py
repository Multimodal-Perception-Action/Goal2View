"""Analytic independent checks for visible, occluded, out-of-view and narrow approaches."""
import os
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/"ray-deps"),str(ROOT.parent)]
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from mesh_views import SceneRays
from policy import approaches

def wall(z):
    return np.array([[[-1,-1,z],[1,-1,z],[1,1,z]],[[-1,-1,z],[1,1,z],[-1,1,z]]],np.float32)
def fixture(block):
    obj=SceneRays.__new__(SceneRays)
    obj.scene=EmbreeScene()
    triangles=wall(2)
    obj.owners=np.array([7,7],int)
    if block:
        triangles=np.concatenate((triangles,wall(1)))
        obj.owners=np.array([7,7,-1,-1])
    obj.geometry=TriangleMesh(obj.scene,triangles)
    obj.samples={7:np.array([[-.3,0,2],[.3,0,2]],np.float32)}
    return obj
origin=np.array([0,0,0])
visible=fixture(False)
assert visible.measure(origin,7)[0][0]==1
assert visible.measure(origin,7,-np.pi/2)[0][0]==0
assert fixture(True).measure(origin,7)[0][0]==0
grid=np.zeros((15,15),bool);grid[7,7]=True
assert not approaches(grid,.05,.25,np.pi/6).any()
grid[7,1:14]=True
assert approaches(grid,.05,.25,np.pi/6)[7,7]
print("PASS: first-hit occlusion, projected visibility, camera bearing, and last-step clearance")
