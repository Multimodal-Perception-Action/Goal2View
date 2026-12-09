"""Replay saved control actions against the original frozen Habitat protocol."""
import gzip,json,sys
from pathlib import Path
import numpy as np
from native2026_common import ROOT,inputs,habitat,reset

method=sys.argv[1]
scene='102343992'
row=json.loads(gzip.decompress((ROOT/'controls'/method/scene/'0.json.gz').read_bytes()))
dataset,cfg,*_=inputs(scene,True)
with habitat.Env(config=cfg,dataset=dataset) as env:
    ep=dataset.episodes[0]
    obs,initial,seed=reset(env,ep)
    assert abs(initial-row['initial'])<1e-6
    errors=[]
    for i,action in enumerate(row['actions']):
        env.step(action)
        errors.append(float(np.linalg.norm(env.sim.get_agent_state().position-np.array(row['positions'][i+1]))))
    metrics=env.get_metrics()
    assert max(errors)<1e-5,(max(errors),method)
    assert abs(metrics['success']-row['success'])<1e-8
    assert abs(metrics['spl']-row['spl'])<1e-6
    assert abs(metrics['distance_to_goal']-row['final'])<1e-5
    result={'method':method,'actions':len(errors),'maximum_position_error_m':max(errors),
            'initial':initial,'success':metrics['success'],'spl':metrics['spl'],
            'original_action_space':str(env.action_space),'status':'passed'}
    (ROOT/'controls'/method/'replay-audit.json').write_text(json.dumps(result,indent=2))
    print('REPLAY_PASSED',json.dumps(result),flush=True)
