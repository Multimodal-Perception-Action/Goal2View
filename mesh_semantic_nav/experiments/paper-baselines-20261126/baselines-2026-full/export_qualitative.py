"""Render the fixed paper example; this script never changes evaluation records.

Camera panels use a common resolution/FOV at each recorded terminal camera pose.
Completed full runs are preferred; preflight controls support early previews.
"""
import gzip, hashlib, json, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import cv2

from native2026_common import ROOT, E, habitat, read_write, camera_mask
from habitat_sim.utils.common import quat_from_coeffs, quat_to_coeffs
import habitat_sim as hs
sys.path.insert(0, str(E/'rss-multimethod-replay-20261128'))
from replay import prepare

SCENE, EPISODE = '2azQ1b91cZZ', '37'
OUT = ROOT/'qualitative'
OUT.mkdir(exist_ok=True)
os.environ['VIS_GPU']='0'
ds, cfg, rays, vertices, faces, owners, colors = prepare('mp3d', SCENE, EPISODE)
ep = ds.episodes[0]
assert ep.object_category == 'sofa'
sensor = cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor
assert (sensor.width, sensor.height) == (640,480)
hfov = float(sensor.hfov)
target_ids = sorted(set(int(g.object_id) for g in ep.goals))
seed = int(hashlib.sha256((SCENE+'/'+EPISODE).encode()).hexdigest()[:8],16)%(2**31-1)
methods = ['ours','partnr','mapg','hovsg','ok_robot','mt_eqa','bim','ovsegdt_gt_mask','threediff_mesh_stop']
doc = dict(scene=SCENE,episode=EPISODE,category='sofa',camera=dict(width=640,height=480,hfov=hfov),
           contour_source='All visible annotated sofas, first-hit ray masks.',methods={})

def source(method):
    if method in ('ovsegdt_gt_mask','threediff_mesh_stop'):
        completed=ROOT/'results'/method/'mp3d'/SCENE/(EPISODE+'.json.gz')
        p=completed if completed.exists() else ROOT/'controls'/method/'mp3d'/SCENE/(EPISODE+'.json.gz')
    elif method=='ours':
        p=E/'final-stop-height-v1/runs/no_stop_check/mp3d'/SCENE/(EPISODE+'.json.gz')
    else:
        group='independent-mapg-bim-hov-v1' if method in ('mapg','hovsg','bim') else 'independent-category-nav-v1'
        p=E/group/'episodes'/method/'mp3d'/SCENE/(EPISODE+'.json.gz')
    return p,json.loads(gzip.decompress(p.read_bytes()))

def action(a):
    return ['stop','move_forward','turn_left','turn_right'].index(a.lower()) if isinstance(a,str) else int(a)

def pose(state):
    return dict(position=state.position.tolist(),rotation_xyzw=quat_to_coeffs(state.rotation).tolist())

with habitat.Env(config=cfg,dataset=ds) as env:
    def reset():
        env.current_episode=ep;env.seed(seed);return env.reset()
    reset()
    views=[(int(g.object_id),v.agent_state) for g in ep.goals for v in g.view_points]
    path=hs.MultiGoalShortestPath()
    path.requested_start=env.sim.get_agent_state().position.copy()
    path.requested_ends=np.array([v.position for _,v in views],dtype='f4')
    assert env.sim.pathfinder.find_path(path)
    oid,end=views[path.closest_end_point_index]
    env.sim.get_observations_at(np.array(end.position),quat_from_coeffs(np.array(end.rotation)),keep_agent_at_new_pose=True)
    doc['reference']=dict(positions=[p.tolist() for p in path.points],length=float(path.geodesic_distance),
                          camera=pose(env.sim.get_agent_state().sensor_states['rgb']),oid=oid)
    for method in methods:
        p,trace=source(method);reset();positions=[env.sim.get_agent_state().position.tolist()]
        for a in trace['actions']:
            env.step(action(a));positions.append(env.sim.get_agent_state().position.tolist())
        err=float(np.linalg.norm(np.asarray(positions)-trace['positions'],axis=1).max())
        metrics=env.get_metrics();length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
        assert env.episode_over and err<1e-5,(method,err)
        assert int(metrics['success'])==trace['success'] and abs(float(metrics['spl'])-trace['spl'])<1e-5
        assert abs(length-trace.get('length_m',trace.get('length')))<1e-4
        camera=trace['sensor_poses']['rgb'] if 'sensor_poses' in trace else pose(env.sim.get_agent_state().sensor_states['rgb'])
        doc['methods'][method]=dict(positions=positions,length=length,success=trace['success'],spl=trace['spl'],
            final=trace['final'],did_stop=action(trace['actions'][-1])==0,actions=len(trace['actions']),
            camera=camera,trace_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pose_error_m=err,
            source_kind='preflight_control' if ROOT/'controls' in p.parents else 'frozen_full_result')
        print('QUALITATIVE_REPLAY_VERIFIED',method,len(trace['actions']),flush=True)

# A free rendering camera at the recorded sensor pose, with the original figure FOV.
with read_write(cfg):
    cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.position=[0.,0.,0.]
with habitat.Env(config=cfg,dataset=ds) as env:
    env.reset()
    for method,row in [('gt',doc['reference']),*doc['methods'].items()]:
        cam=row['camera']
        obs=env.sim.get_observations_at(np.array(cam['position']),quat_from_coeffs(np.array(cam['rotation_xyzw'])),keep_agent_at_new_pose=True)
        actual=env.sim.get_agent_state().sensor_states['rgb']
        assert np.linalg.norm(actual.position-cam['position'])<1e-5
        assert abs(abs(np.dot(quat_to_coeffs(actual.rotation),cam['rotation_xyzw']))-1)<1e-5
        rgb=np.ascontiguousarray(obs['rgb'][...,:3])
        mx=camera_mask(rays,actual,hfov,480,640,target_ids)
        assert cv2.imwrite(str(OUT/(method+'.png')),rgb[:,:,::-1])
        contours,_=cv2.findContours(mx.astype('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        vectors=[c[:,0,:].tolist() for c in contours if len(c)>=3]
        (OUT/(method+'-contours.json')).write_text(json.dumps(dict(width=640,height=480,contours=vectors)))
        row.update(mask_pixels=int(mx.sum()),rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())

# Keep a scene cutaway around the union of all actual routes, including the two new ones.
routes=np.concatenate([doc['reference']['positions']]+[r['positions'] for r in doc['methods'].values()])
tree=cKDTree(routes[:,[0,2]])
keep=[]
for start in range(0,len(faces),150000):
    idx=faces[start:start+150000];centers=vertices[idx].mean(axis=1)
    distance,nearest=tree.query(centers[:,[0,2]])
    height=centers[:,1]-routes[nearest,1]
    keep.append((distance<3.1)&(height>=-.45)&(height<=1.65))
keep=np.concatenate(keep);idx=faces[keep];ids,inverse=np.unique(idx,return_inverse=True)
np.savez_compressed(OUT/'cutaway.npz',verts=vertices[ids].astype('f4'),faces=inverse.reshape(-1,3).astype('i4'),
                    colors=colors[ids],owners=owners[keep].astype('i4'))
(OUT/'verified.json').write_text(json.dumps(doc,indent=2,allow_nan=False))
print('QUALITATIVE_EXPORT_COMPLETE',hfov,len(ids),len(idx),flush=True)
