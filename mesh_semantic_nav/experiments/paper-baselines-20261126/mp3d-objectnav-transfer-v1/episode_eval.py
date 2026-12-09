"""Use Habitat's actual ObjectNav task and native metrics; policies see category only."""
import gzip, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import habitat,habitat_sim
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from geometry import D,F,rays
E=D.parent
sys.path[:0]=[str(E/'visibility-endpoint-v1'),str(E/'external-four-v1')]
from dual_map.hssd_policy import DualMapPolicy
from hov_policy import VoronoiPolicy
from policy import VisibilityPolicy
class MatchedHOV(VisibilityPolicy,VoronoiPolicy):pass
class DetourPlan(DualMapPolicy):
    """Habitat's native multi-endpoint Recast/Detour search on the shared target region."""
    def plan(self,p):
        cells=np.argwhere(self.target & self.free & ~self.banned)
        if not len(cells):return False
        pts=self.cells(cells);world=np.column_stack([pts[:,0],np.full(len(pts),p[1]),pts[:,1]]).astype('f4')
        path=habitat_sim.MultiGoalShortestPath();path.requested_start=np.asarray(p,'f4');path.requested_ends=world
        self.plans+=1
        if not self.pf.find_path(path):return False
        route=np.array(path.points)
        if not len(route):return False
        # The unchanged base controller tracks a densely sampled 2-D route.
        dense=[route[0,[0,2]]]
        for a,b in zip(route,route[1:]):
            n=max(1,int(np.ceil(np.linalg.norm(b-a)/self.res)))
            dense.extend(np.linspace(a[[0,2]],b[[0,2]],n+1)[1:])
        self.route=np.asarray(dense);self.route_i=0
        cell=self.rc(self.route[-1]);self.trace.append(dict(plan=self.plans,endpoint_rc=list(map(int,cell)),cells=len(dense)))
        return True
class MatchedNative(VisibilityPolicy,DetourPlan):pass
def evaluate(method,phase,s):
    import warnings
    warnings.filterwarnings('ignore',category=DeprecationWarning)
    fast=os.environ.get('MP3D_FAST')=='1'
    density=os.environ.get('MP3D_AUDIT')=='1'
    select=F[phase][s];folder=D/('audit-runs' if density else 'runs')/method/s;folder.mkdir(parents=True,exist_ok=True)
    if fast:
        from fast_eval import multi
        import dual_map.hssd_policy as prior
        prior.multi_source_goals=multi
    if all((folder/(i+'.json')).is_file() for i in select):return
    doc=gzip.open(D/'data/val/content'/(s+'.json.gz'),'rt').read()
    ds=ObjectNavDatasetV1();ds.from_json(doc)
    for ep in ds.episodes:ep.scene_id=F['meshes'][s]
    eps={e.episode_id:e for e in ds.episodes}
    ds.episodes=[eps[i] for i in select]
    cfg=habitat.get_config('benchmark/nav/objectnav/objectnav_mp3d.yaml',overrides=['habitat.environment.iterator_options.shuffle=false','habitat.simulator.habitat_sim_v0.gpu_device_id=1'])
    task=cfg.habitat.task.measurements
    assert task.distance_to_goal.distance_to=='VIEW_POINTS' and task.success.success_distance==.1 and cfg.habitat.environment.max_episode_steps==500
    vis=method in ['dual','hovsg-matched','habitat-detour']; maps=(D/'maps/known' if vis or method=='hovsg' else D/'maps'/method)
    if method=='clio':maps=D/'clio-out/semantic_maps'
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor;hfov=np.deg2rad(rgb.hfov)
    camera=(rgb.position[1],hfov,2*np.arctan(np.tan(hfov/2)*rgb.height/rgb.width))
    if fast:
        from habitat.config import read_write
        with read_write(cfg):cfg.habitat.simulator.agents.main_agent.sim_sensors={}
    geometry=rays(s) if vis else None; features={}
    actor_type={'dual':VisibilityPolicy,'hovsg-matched':MatchedHOV,'hovsg':VoronoiPolicy,'habitat-detour':MatchedNative}.get(method,DualMapPolicy)
    opts=dict(maps=maps,step_m=cfg.habitat.simulator.forward_step_size,turn_deg=cfg.habitat.simulator.turn_angle)
    if vis:opts.update(rays=geometry,camera=camera,features=features,select=True,stop=True)
    with habitat.Env(config=cfg,dataset=ds) as env:
        for i in select:
            out=folder/(i+'.json')
            if out.is_file():continue
            ep=eps[i];key=s+'/'+i;seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
            env.current_episode=ep;env.seed(seed);env.reset()
            p=np.asarray(env.sim.get_agent_state().position);assert np.linalg.norm(p-ep.start_position)<.01
            initial=float(env.get_metrics()['distance_to_goal']);assert np.isfinite(initial)
            actor=actor_type(env.sim,s,ep.object_category,**opts)
            actions=[];xyz=[p.tolist()];length=0.;t=time.monotonic()
            while not env.episode_over:
                action=actor.act().lower();env.step(action);actions.append(action)
                q=np.asarray(env.sim.get_agent_state().position);length+=float(np.linalg.norm(p-q));xyz.append(q.tolist());p=q
            metrics=env.get_metrics();success=int(metrics['success']);spl=float(metrics['spl']);final=float(metrics['distance_to_goal'])
            assert success==int(actions[-1]=='stop' and final<.1)
            if initial>0:assert abs(spl-success*initial/max(length,initial))<1e-4
            row=dict(key=key,method=method,success=success,spl=spl if math.isfinite(spl) else None,goal=ep.object_category,initial=initial,final=final if math.isfinite(final) else None,steps=len(actions),actions=actions,positions=xyz,length_m=length,stop=actor.stop_reason,plans=actor.trace,seconds=time.monotonic()-t)
            tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(out)
            print(method,key,success,spl,len(actions),flush=True)
if __name__=='__main__':
    import fcntl
    m,phase,s=sys.argv[1:4]
    folder=D/'locks';folder.mkdir(exist_ok=True)
    mode='audit' if os.environ.get('MP3D_AUDIT')=='1' else 'score'
    with (folder/f'{mode}-{m}-{s}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        evaluate(m,phase,s)

