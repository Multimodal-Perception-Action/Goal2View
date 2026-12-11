import json,math,os
from pathlib import Path
from native2026_common import ROOT,MANIFEST,inputs,habitat,reset,save
key=next(k for k,r in MANIFEST['references'].items() if k.startswith('hssd/') and r['initial'] is None)
dataset,scene,episode=key.split('/')
os.environ['EVAL_IDS']=json.dumps([episode]);os.environ['EVAL_SCENE']=scene
data,cfg,*_=inputs(scene,True)
with habitat.Env(config=cfg,dataset=data) as env:
    obs,initial,seed=reset(env,data.episodes[0]);p=env.sim.get_agent_state().position.tolist()
    assert not math.isfinite(initial)
    env.step(0)
    row=save(env,data.episodes[0],initial,[0],[p,env.sim.get_agent_state().position.tolist()],
             'scorer_calibration',scene,True,{'reason':'nonfinite_initial_distance_preflight'})
    assert row['success']==0 and row['spl'] is None and row['initial'] is None
(ROOT/'controls/nonfinite-audit.json').write_text(json.dumps({'status':'passed','key':key,'success':0,'spl':None},indent=2))
print('NONFINITE_SCORER_AUDIT_PASSED',key,flush=True)
