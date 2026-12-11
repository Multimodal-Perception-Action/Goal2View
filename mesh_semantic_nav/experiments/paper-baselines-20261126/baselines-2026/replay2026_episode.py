"""Independent audit of any completed frozen-cohort action sequence."""
import gzip,json,sys
from pathlib import Path
import numpy as np
from native2026_common import ROOT,inputs,habitat,reset
method,scene,episode=sys.argv[1:4]
row=json.loads(gzip.decompress((ROOT/'results'/method/scene/(episode+'.json.gz')).read_bytes()))
dataset,cfg,*_=inputs(scene,False)
ep=next(e for e in dataset.episodes if e.episode_id==episode)
with habitat.Env(config=cfg,dataset=dataset) as env:
    obs,initial,seed=reset(env,ep)
    assert abs(initial-row['initial'])<1e-6
    errors=[]
    for i,action in enumerate(row['actions']):
        env.step(action)
        errors.append(float(np.linalg.norm(env.sim.get_agent_state().position-np.array(row['positions'][i+1]))))
    metrics=env.get_metrics()
    assert max(errors)<1e-5,(max(errors),method,scene,episode)
    assert abs(metrics['success']-row['success'])<1e-8
    assert abs(metrics['spl']-row['spl'])<1e-6
    assert abs(metrics['distance_to_goal']-row['final'])<1e-5
    result={'method':method,'scene':scene,'episode':episode,'actions':len(errors),
            'maximum_position_error_m':max(errors),'initial':initial,
            'success':metrics['success'],'spl':metrics['spl'],'status':'passed'}
    dest=ROOT/'audits';dest.mkdir(exist_ok=True)
    (dest/(method+'-'+scene+'-'+episode+'.json')).write_text(json.dumps(result,indent=2))
    print('INDEPENDENT_REPLAY_PASSED',json.dumps(result),flush=True)
