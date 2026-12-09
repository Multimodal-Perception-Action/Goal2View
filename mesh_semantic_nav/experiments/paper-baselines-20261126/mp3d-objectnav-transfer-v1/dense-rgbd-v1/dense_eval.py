"""Original MP3D actions and scoring, with maps loaded from the new study only."""
import json,sys,os,fcntl
import numpy as np
from layout import *
sys.path.insert(0,str(PREVIOUS))
import episode_eval as native
def observed_rays(s):
    from mesh_views import SceneRays,EmbreeScene,TriangleMesh
    root=WORK/'ray-mesh';info=json.loads((root/(s+'.json')).read_bytes());alias=info['ids']
    class Rays(SceneRays):
        def measure(self,eyes,owner,yaw=None,hfov=np.pi/2,vfov=np.pi/2):
            canonical=alias[str(owner)]
            if canonical not in self.samples:
                n=len(np.atleast_2d(eyes));return np.zeros(n),np.zeros(n)
            return super().measure(eyes,canonical,yaw,hfov,vfov)
    rays=Rays.__new__(Rays)
    with np.load(root/(s+'.npz')) as z:
        rays.owners=z['owners'];rays.scene=EmbreeScene();rays.geometry=TriangleMesh(rays.scene,z['v'],z['f'])
    with np.load(root/(s+'.samples.npz')) as z:rays.samples={int(k):z[k] for k in z}
    return rays
def run(m,phase,s):
    native.D=WORK
    if m=='dual':native.rays=observed_rays
    folder=WORK/'locks';folder.mkdir(exist_ok=True)
    tag='audit' if os.environ.get('MP3D_AUDIT')=='1' else 'run'
    with (folder/f'{m}-{s}-{tag}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);native.evaluate(m,phase,s)
if __name__=='__main__':run(*sys.argv[1:])

