"""Read-only replay of independent policies and evaluator-only GT in the original Habitat environment."""
import gzip, hashlib, json, os, sys
from pathlib import Path
import numpy as np
import cv2
import habitat, habitat_sim as hs
from habitat_sim.utils.common import quat_from_coeffs
from scipy.spatial import cKDTree

E = Path(os.environ["E"])
BASE = E / "rss-multimethod-replay-20261128"
sys.path.insert(0, str(BASE))
from replay import prepare, mask

def save_rgb(file, image):
    assert cv2.imwrite(str(file), np.asarray(image[:, :, :3])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])

def cut(out, routes, v, faces, owners, colors):
    pts=np.concatenate(routes)
    tree=cKDTree(pts[:,[0,2]])
    keep=[]
    for chunk in range(0,len(faces),150000):
        tri=faces[chunk:chunk+150000]
        centers=v[tri].mean(axis=1)
        dist,idx=tree.query(centers[:,[0,2]])
        dy=centers[:,1]-pts[idx,1]
        keep.append((dist<3.1)&(dy>=-.45)&(dy<=1.65))
    keep=np.concatenate(keep)
    ids, inverse=np.unique(faces[keep],return_inverse=True)
    f=inverse.reshape(-1,3).astype('i4');p=v[ids].astype('f4')
    if colors is None:
        tri=p[f]; normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
        light=np.abs(normal@np.array([.34,.82,.46]));w=np.zeros(len(p));n=np.zeros(len(p))
        for i in range(3):
            np.add.at(w,f[:,i],light);np.add.at(n,f[:,i],1)
        c=((.59+.41*w/n)[:,None]*[212,213,206]).astype('u1')
    else:c=colors[ids]
    np.savez_compressed(out/'cutaway.npz',verts=p,faces=f,owners=owners[keep].astype('i4'),colors=c)

def run(d,s,i):
    key=f'{d}-{s}-{i}';out=Path(__file__).resolve().parent/'assets'/key
    out.mkdir(parents=True,exist_ok=True)
    prev=json.loads((BASE/'data'/key/'verified.json').read_bytes())
    ds,cfg,rays,v,f,owners,colors=prepare(d,s,i)
    ep=ds.episodes[0];rec={'methods':{}}
    assert ep.object_category==prev['category']
    routes=[np.array(a['positions']) for a in prev['methods'].values()]
    with habitat.Env(config=cfg,dataset=ds) as env:
        def reset():
            env.current_episode=ep
            env.seed(int(hashlib.sha256((s+'/'+i).encode()).hexdigest()[:8],16)%(2**31-1))
            return env.reset()
        reset()
        start=env.sim.get_agent_state().position.copy()
        for p in routes: assert np.linalg.norm(p[0]-start)<.001
        allv=[(g.object_id,view.agent_state) for g in ep.goals for view in g.view_points]
        req=hs.MultiGoalShortestPath(); req.requested_start=start
        req.requested_ends=np.array([p.position for oid,p in allv],dtype='f4')
        assert env.sim.pathfinder.find_path(req)
        idx=req.closest_end_point_index;oid,pose=allv[idx];dist=float(req.geodesic_distance)
        expected=float(env.get_metrics()['distance_to_goal'])
        assert abs(dist-expected)<1e-4,(dist,expected)
        route=np.array(req.points)
        assert abs(np.linalg.norm(np.diff(route,axis=0),axis=1).sum()-dist)<.005
        assert np.linalg.norm(route[-1]-pose.position)<.005
        rgb=env.sim.get_observations_at(np.array(pose.position),quat_from_coeffs(np.array(pose.rotation)),keep_agent_at_new_pose=True)['rgb']
        assert np.linalg.norm(env.sim.get_agent_state().position-pose.position)<.001
        save_rgb(out/'gt.jpg',rgb)
        rec['gt']=dict(oid=str(oid),reference_index=int(idx),position=pose.position,rotation=pose.rotation,
              positions=route.tolist(),length=dist,total_views=len(allv),object_count=len(ep.goals),
              camera='official viewpoint position and rotation; post-hoc only')
        routes.append(route)
        for m in ['mapg','bim','hovsg']:
            src=E/'independent-mapg-bim-hov-v1'/'episodes'/m/d/s/(i+'.json.gz')
            raw=src.read_bytes();t=json.loads(gzip.decompress(raw))
            obs=reset();start_sha=hashlib.sha256(np.ascontiguousarray(obs['rgb']).tobytes()).hexdigest()
            assert np.allclose(env.sim.get_agent_state().position,t['start'],atol=1.e-4)
            positions=[env.sim.get_agent_state().position.tolist()]
            for a in t['actions']:
                obs=env.step(a);positions.append(env.sim.get_agent_state().position.tolist())
            xy=np.array(positions);err=float(np.linalg.norm(xy-np.array(t['positions']),axis=1).max())
            metrics=env.get_metrics(); length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())
            assert env.episode_over and err<.001 and abs(length-t['length_m'])<.001
            assert int(metrics['success'])==t['success'] and abs(t['spl']-metrics['spl'])<1e-5 and abs(t['final']-metrics['distance_to_goal'])<.001
            oid=int(t['goal']['oid']) if t['goal'] else -1
            im=obs['rgb'][:,:,:3];cam=env.sim.get_agent_state().sensor_states['rgb']
            mx=mask(rays,cam,cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.hfov,im.shape[:2],oid) if oid>=0 else np.zeros(im.shape[:2],bool)
            save_rgb(out/(m+'.jpg'),im);assert cv2.imwrite(str(out/(m+'-mask.png')),mx.astype('u1')*255)
            rec['methods'][m]=dict(oid=oid,positions=positions,length=length,spl=t['spl'],success=t['success'],
                distance=t['final'],reason=t['reason'],did_stop=t['actions'][-1]==0,pixels=int(mx.sum()),pose_error_m=err,
                trace_sha256=hashlib.sha256(raw).hexdigest(),start_sha256=start_sha)
            routes.append(xy)
            print(key,m,oid,t['success'],t['final'],flush=True)
    cut(out,routes,v,f,owners,colors)
    (out/'verified.json').write_text(json.dumps(rec,allow_nan=False))
    print(key,'GT',rec['gt']['oid'],dist,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
