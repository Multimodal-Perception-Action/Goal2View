import gzip,json,math,os,sys
from pathlib import Path
import numpy as np
from native2026_common import ROOT,BASE,DATASET,MANIFEST,inputs,habitat,reset
method,scene,episode=sys.argv[1:4]
os.environ['EVAL_IDS']=json.dumps([episode]);os.environ['EVAL_SCENE']=scene
row=json.loads(gzip.decompress((ROOT/'controls'/method/DATASET/scene/(episode+'.json.gz')).read_bytes()))
if DATASET=='hssd':
    previous=json.loads(gzip.decompress((BASE/'controls'/method/scene/(episode+'.json.gz')).read_bytes()))
    assert row['actions']==previous['actions'] and np.array_equal(row['positions'],previous['positions']),('Native policy changed',method)
    assert row['success']==previous['success'] and row['spl']==previous['spl']
dataset,cfg,*_=inputs(scene,True)
with habitat.Env(config=cfg,dataset=dataset) as env:
    obs,initial,seed=reset(env,dataset.episodes[0]);errors=[]
    for i,action in enumerate(row['actions']):
        env.step(action);errors.append(float(np.linalg.norm(env.sim.get_agent_state().position-np.array(row['positions'][i+1]))))
    metrics=env.get_metrics()
    assert max(errors)<1e-5
    assert int(metrics['success'])==row['success'] and abs(float(metrics['spl'])-row['spl'])<1e-6
    assert abs(float(metrics['distance_to_goal'])-row['final'])<1e-5
audit=dict(method=method,dataset=DATASET,scene=scene,episode=episode,status='passed',
           previous_native_control_reproduced=DATASET=='hssd',maximum_position_error_m=max(errors),
           initial=initial,success=row['success'],spl=row['spl'],actions=len(errors))
dest=ROOT/'controls'/method/(DATASET+'-audit.json');dest.write_text(json.dumps(audit,indent=2))
print('FULL_CONTROL_AUDIT_PASSED',json.dumps(audit),flush=True)
