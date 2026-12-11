"""Rebuild independent case panels from the closed-loop traces on host 106."""
import gzip,hashlib,json,os,sys
from pathlib import Path
import numpy as np
import cv2,habitat,habitat_sim as hs
from habitat_sim.utils.common import quat_from_coeffs
from extract import cut,save_rgb,prepare,mask
ROOT=Path(__file__).resolve().parent
E=Path(os.environ['E'])
def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)
def action(v):
    return ['stop','move_forward','turn_left','turn_right'].index(v.lower()) if isinstance(v,str) else int(v)
def source(d,s,i,m):
    if m=='ours':
        return E/'instance-observability-v1/runs/views_recovery'/d/s/(i+'.json.gz')
    group='independent-mapg-bim-hov-v1' if m in ['mapg','bim','hovsg'] else 'independent-category-nav-v1'
    return E/group/'episodes'/m/d/s/(i+'.json.gz')
def original(d,s,i):
    group='mp3d-multifloor-v1' if d=='mp3d' else 'hssd-surface-transfer-v1'
    return E/group/'runs'/s/(i+'.json')
def verify_existing(d,s,i):
    new=read(source(d,s,i,'ours'));old=read(original(d,s,i))
    assert list(map(action,new['actions']))==list(map(action,old['actions']))
    assert np.allclose(new['positions'],old['positions'],atol=1.e-6,rtol=0)
    assert new['plans'][-1]['object_id']==old['plans'][-1]['object_id']
    for k in ['success','spl','length_m','final']:assert abs(new[k]-old[k])<1e-5
    return dict(actions=len(new['actions']),matching_full_trajectory=True,trace_sha256=hashlib.sha256(source(d,s,i,'ours').read_bytes()).hexdigest())
def render(d,s,i):
    key=f'{d}-{s}-{i}';out=ROOT/'assets'/key;out.mkdir(parents=True,exist_ok=True)
    ds,cfg,rays,v,f,owners,colors=prepare(d,s,i); ep=ds.episodes[0];routes=[]
    data={'dataset':d,'scene':s,'episode':i,'category':ep.object_category,'methods':{}}
    seed=int(hashlib.sha256((s+'/'+i).encode()).hexdigest()[:8],16)%(2**31-1)
    with habitat.Env(config=cfg,dataset=ds) as env:
        def reset():
            env.current_episode=ep;env.seed(seed);return env.reset()
        reset();start=env.sim.get_agent_state().position.copy()
        vs=[(g.object_id,v.agent_state) for g in ep.goals for v in g.view_points]
        q=hs.MultiGoalShortestPath();q.requested_start=start;q.requested_ends=np.array([p.position for _,p in vs],dtype='f4')
        assert env.sim.pathfinder.find_path(q)
        oid,state=vs[q.closest_end_point_index];dist=float(q.geodesic_distance)
        assert abs(dist-env.get_metrics()['distance_to_goal'])<.0001
        data['gt']=dict(oid=int(oid),length=dist,positions=np.asarray(q.points).tolist(),total_views=len(vs));routes.append(np.asarray(q.points))
        obs=env.sim.get_observations_at(np.array(state.position),quat_from_coeffs(np.array(state.rotation)),keep_agent_at_new_pose=True)
        save_rgb(out/'gt.jpg',obs['rgb'])
        for m in ['ours','partnr','mapg','hovsg','habitat_snap','ok_robot','mt_eqa','bim']:
            src=source(d,s,i,m);r=read(src);obs=reset()
            points=[env.sim.get_agent_state().position.tolist()]
            assert np.allclose(points[0],start,atol=.0001)
            for a in r['actions']:
                obs=env.step(action(a));points.append(env.sim.get_agent_state().position.tolist())
            err=float(np.linalg.norm(np.array(points)-np.array(r['positions']),axis=-1).max())
            assert err<.001 and env.episode_over
            metrics=env.get_metrics();length=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
            assert abs(length-r['length_m'])<.001 and metrics['success']==r['success'] and abs(metrics['spl']-r['spl'])<.0001
            assert abs(metrics['distance_to_goal']-r['final'])<.001
            if m=='ours':oid=int(r['plans'][-1]['object_id']) if r['plans'] else -1
            else:oid=int(r['goal']['oid']) if r.get('goal') else -1
            img=obs['rgb'][:,:,:3];cam=env.sim.get_agent_state().sensor_states['rgb']
            mx=mask(rays,cam,cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.hfov,img.shape[:2],oid) if oid>=0 else np.zeros(img.shape[:2],bool)
            save_rgb(out/(m+'.jpg'),img);assert cv2.imwrite(str(out/(m+'-mask.png')),mx.astype('u1')*255)
            data['methods'][m]=dict(oid=oid,length=length,spl=float(r['spl']),success=int(r['success']),distance=float(r['final']),
                    positions=points,did_stop=action(r['actions'][-1])==0,pixels=int(mx.sum()),pose_error_m=err,
                    events=r.get('events',[]),trace_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
            routes.append(np.array(points))
    cut(out,routes,v,f,owners,colors)
    (out/'verified.json').write_text(json.dumps(data,allow_nan=False))
    print(key,'verified',flush=True)
if __name__=='__main__':
    a=ROOT/'assets';a.mkdir(exist_ok=True)
    v={f'{d}-{s}-{i}':verify_existing(d,s,i) for d,s,i in [('hssd','102343992','0'),('mp3d','2azQ1b91cZZ','37'),('mp3d','2azQ1b91cZZ','158')]}
    (a/'unchanged.json').write_text(json.dumps(v,indent=2))
    for i in ['58','153']:render('mp3d','2azQ1b91cZZ',i)
