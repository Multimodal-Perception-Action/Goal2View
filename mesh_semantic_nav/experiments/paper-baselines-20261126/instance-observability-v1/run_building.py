import gzip,json,math,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'visible-stop-147-independent-v1'))
from context147 import geometry,Surface,habitat,reset,finite,write,archived
from station_policy import SupportedNavigator

def run(stage,ds,building):
    f=json.loads((root/'protocol.json').read_bytes())
    ids=f['tasks'][ds][stage][building]
    def output(method,i):return root/'runs'/method/ds/building/(i+'.json.gz')
    methods=f['methods']
    todo=[i for i in ids if any(not output(method,i).exists() for method in methods)]
    if not todo:return
    data,cfg,params=geometry(ds,building,todo)
    with habitat.Env(config=cfg,dataset=data) as env:
        surface=Surface(env.sim.pathfinder,*params)
        for ep in data.episodes:
            key=building+'/'+ep.episode_id
            for method in methods:
                dest=output(method,ep.episode_id)
                if dest.exists():continue
                reset(env,ep,key)
                start=env.sim.get_agent_state().position
                assert np.linalg.norm(start-ep.start_position)<.01
                initial=finite(env.get_metrics()['distance_to_goal'])
                if stage=='pilot':
                    old=archived(ds,key);assert old['category']==ep.object_category
                    assert old['initial']==initial or abs(old['initial']-initial)<1e-4
                actor=SupportedNavigator(env.sim,surface,ep.object_category,method=='views_recovery')
                acts=[];xyz=[start.tolist()]
                while not env.episode_over:
                    a=actor.act().lower();env.step(a)
                    acts.append(a);xyz.append(env.sim.get_agent_state().position.tolist())
                met=env.get_metrics();end=finite(met['distance_to_goal'])
                sr=int(met['success']);spl=finite(met['spl'])
                assert sr==int(acts[-1]=='stop' and end is not None and end<.1)
                length=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum())
                if initial is not None and initial>0:assert abs(spl-sr*initial/max(initial,length))<1e-4
                write(dest,dict(key=key,category=ep.object_category,protocol=f['policy_sha256'],method=method,initial=initial,
                    success=sr,spl=spl,final=end,length_m=length,stop=actor.stop_reason,plans=actor.trace,
                    events=actor.events,actions=acts,positions=xyz))
                print(key,method,sr,len(acts),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
