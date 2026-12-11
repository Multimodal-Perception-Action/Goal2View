"""Sixteen target-independent native RGB-D and registered anonymous instance views."""
from pathlib import Path
import json, hashlib
import habitat_sim as hs
import numpy as np
from scipy.spatial.transform import Rotation
from habitat_sim.utils.common import quat_from_angle_axis
D=Path(__file__).resolve().parent
F=json.loads((D/'frozen/freeze.json').read_bytes())
def build(s):
    root=D/'frames'/s;root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').is_file():return
    cfg=hs.SimulatorConfiguration();cfg.scene_id=F['meshes'][s];cfg.enable_physics=False;cfg.gpu_device_id=1
    agent=hs.agent.AgentConfiguration();specs=[]
    for name,typ in [('rgb',hs.SensorType.COLOR),('depth',hs.SensorType.DEPTH),('instance',hs.SensorType.SEMANTIC)]:
        spec=hs.CameraSensorSpec();spec.uuid=name;spec.sensor_type=typ;spec.resolution=[120,160];spec.hfov=90
        spec.position=[0,1.1,0];specs.append(spec)
    agent.sensor_specifications=specs
    K=np.array([[80,0,79.5],[0,80,59.5],[0,0,1.]])
    records=[]
    with hs.Simulator(hs.Configuration(cfg,[agent])) as sim:
        pf=sim.pathfinder; assert pf.load_nav_mesh(str(Path(cfg.scene_id).with_suffix('.navmesh')))
        pf.seed(119);pts=np.array([pf.get_random_navigable_point() for _ in range(256)])
        pts=pts[np.isfinite(pts).all(1)];indices=[np.linalg.norm(pts-np.median(pts,0),axis=1).argmin()]
        for _ in range(3):indices.append(np.linalg.norm(pts[:,None]-pts[indices],axis=2).min(1).argmax())
        agent=sim.get_agent(0)
        for n,idx in enumerate(indices):
            for j in range(4):
                st=hs.AgentState();st.position=pts[idx];st.rotation=quat_from_angle_axis(-j*np.pi/2,np.array([0.,1.,0.]));agent.set_state(st)
                obs=sim.get_sensor_observations(); ss=agent.get_state().sensor_states['rgb'];q=ss.rotation
                pose=np.eye(4);pose[:3,:3]=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()@np.diag([1.,-1.,-1.]);pose[:3,3]=ss.position
                depth=obs['depth'].copy();depth[(depth<.15)|(depth>5)|~np.isfinite(depth)]=0
                ids=obs['instance'].astype(np.int32); ids[depth==0]=-1
                dest=root/f'v{n}-{j}.npz'
                np.savez_compressed(dest,rgb=obs['rgb'][:,:,:3],depth=depth,instance=ids,camera_to_world=pose,K=K)
                records.append(dict(file=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),unique_ids=len(np.unique(ids[depth>0])),depth_pixels=int((depth>0).sum())))
    assert max(x['unique_ids'] for x in records)>2, 'No valid instance stream'
    tmp=root/'manifest.tmp';tmp.write_text(json.dumps(dict(scene=s,frames=records,seed=119,positions=pts[indices].tolist())));tmp.replace(root/'manifest.json')
    print(s,len(records),flush=True)
if __name__=='__main__':
    for s in list(F['pilot'])+[s for s in F['full'] if s not in F['pilot']]:build(s)

