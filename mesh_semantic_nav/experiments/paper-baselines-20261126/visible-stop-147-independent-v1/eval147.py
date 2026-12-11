"""Closed-loop evaluation. Labels and distances are available only to this harness."""
import math,sys
from context147 import *
from quality147 import RevisedNavigator

def run(stage,ds,scene):
    frozen=json.loads((ROOT/'freeze.json').read_bytes())
    keys=[k for k in frozen[stage][ds] if k.split('/')[0]==scene]
    def dest(k):return ROOT/'runs'/ds/(k+'.json.gz')
    ids=[k.split('/')[1] for k in keys if not dest(k).exists()]
    if not ids:return
    dataset,cfg,params=geometry(ds,scene,ids)
    with habitat.Env(config=cfg,dataset=dataset) as env:
        surface=Surface(env.sim.pathfinder,*params)
        for ep in dataset.episodes:
            k=scene+'/'+ep.episode_id
            reset(env,ep,k)
            p=env.sim.get_agent_state().position
            assert np.linalg.norm(p-ep.start_position)<.01
            initial=finite(env.get_metrics()['distance_to_goal'])
            actor=RevisedNavigator(env.sim,surface,ep.object_category)
            actions=[];positions=[p.tolist()]
            while not env.episode_over:
                a=actor.act().lower();env.step(a)
                actions.append(a);positions.append(env.sim.get_agent_state().position.tolist())
            metrics=env.get_metrics();success=int(metrics['success']);spl=finite(metrics['spl']);final=finite(metrics['distance_to_goal'])
            length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
            assert success==int(actions[-1]=='stop' and final is not None and final<.1)
            if initial is not None and initial>0:assert math.isclose(spl,success*initial/max(initial,length),abs_tol=1e-4)
            old=archived(ds,k)
            assert old['category']==ep.object_category and (initial==old['initial'] or abs(initial-old['initial'])<1e-4)
            write(dest(k),dict(key=k,category=ep.object_category,success=success,spl=spl,initial=initial,final=final,
                stop=actor.stop_reason,plans=actor.trace,changes=actor.changes,actions=actions,positions=positions,length_m=length))
            print(k,success,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
