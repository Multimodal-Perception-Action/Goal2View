import sys
from pathlib import Path
import numpy as np
import importlib.util
spec=importlib.util.spec_from_file_location('external_stance_eval',Path(__file__).with_name('evaluate.py'))
evaluate=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=evaluate
spec.loader.exec_module(evaluate)
ROOT=evaluate.ROOT
from authors import ViewExpert
from native_view import NativeViewExpert
from sampler_audit import audit

current_geometry={}

class VerifiedNativeView(NativeViewExpert):
    def __init__(self,rays):
        super().__init__(rays,224)
        self.verified=False
    def choose(self,pts,oid,lo,hi,hfov,vfov):
        current_geometry[oid]=(self.rays,lo,hi)
        if not self.verified and len(pts):
            scalar=ViewExpert(self.rays)
            crop=NativeViewExpert(self.rays,64)
            for p in pts[:4]:
                score,yaw=scalar.score(p,oid,lo,hi,hfov,vfov)
                score2,yaw2=crop.score(p,oid,lo,hi,hfov,vfov)
                assert np.isclose(score,score2,atol=1e-4,rtol=0), (score,score2)
            self.verified=True
        return super().choose(pts,oid,lo,hi,hfov,vfov)

def main():
    ds,scene,phase=sys.argv[1:]
    evaluate.ViewExpert=VerifiedNativeView
    execute=evaluate.execute_new
    def execute_and_audit(env,*args):
        recorded=execute(env,*args)
        ep=env.current_episode
        key=scene+'/'+ep.episode_id
        original=evaluate.stored(ROOT/'episodes'/'partnr'/ds/(key+'.json.gz'))
        oid=original['instance']
        rays,lo,hi=current_geometry[oid] if oid is not None else (None,None,None)
        env._stance_audit_scene=scene
        evaluate.reset(env,ep,key)
        audit(ds,env,rays,oid,lo,hi)
        return recorded
    evaluate.execute_new=execute_and_audit
    store=evaluate.store_record
    def save_native(path,record):
        record['method']='mteqa224'
        store(path,record)
    evaluate.store_record=save_native
    # Share frozen inputs and the controller but never overwrite the 64px results.
    evaluate.path=lambda ds,method,key: ROOT/'episodes'/'mteqa224'/ds/(key+'.json.gz')
    from scene_guard import locked
    with locked('native',ds,scene):evaluate.run(ds,scene,phase,['mteqa'])

if __name__=='__main__':main()

