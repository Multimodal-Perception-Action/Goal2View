"""Replay unchanged PARTNR choices and retain all author test-batch samples for scoring."""
import ast
import hashlib
import math
import random
import numpy as np
import authors
from external_stance_eval import ROOT, seed, stored, store_record, reference_mask

def audit(ds,env,rays,oid,lo,hi):
    ep=env.current_episode
    original=env.sim.get_agent_state().position.copy()
    # The benchmark episode's scene_id may be an asset path, so use the driver's scene key.
    scene=env._stance_audit_scene
    key=scene+'/'+ep.episode_id
    out=ROOT/'partnr-sampler-audit'/ds/(key+'.json.gz')
    if out.exists():return
    old=stored(ROOT/'episodes'/'partnr'/ds/(key+'.json.gz'))
    assert old['instance']==oid and np.linalg.norm(np.asarray(old['start'])-original)<1e-5
    allsamples=[]
    picks=[]
    if oid is not None:
        loader=authors.source_functions
        def load(file,names,ns):
            vals=loader(file,names,ns)
            if file=='navmesh_utils.py' and 'embodied_unoccluded_navmesh_snap' in names:
                tree=ast.parse((authors.SOURCES/file).read_text())
                fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='embodied_unoccluded_navmesh_snap')
                # One read-only trace immediately after the author sorts its test batch.
                markers=[i for i,n in enumerate(fn.body) if isinstance(n,ast.Expr) and
                         isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and
                         n.value.func.attr=='sort' and isinstance(n.value.func.value,ast.Name) and
                         n.value.func.value.id=='test_batch']
                assert len(markers)==1
                fn.body.insert(markers[0]+1,ast.parse('capture_batch(test_batch)').body[0])
                ns['capture_batch']=lambda batch:allsamples.extend(np.asarray(x[0],'f4').copy() for x in batch)
                exec(compile('from __future__ import annotations\n'+ast.unparse(fn),file,'exec'),ns)
                return [ns[n] for n in names]
            return vals
        sd=seed(key)
        random.seed(sd);np.random.seed(sd);env.sim.pathfinder.seed(sd)
        authors.source_functions=load
        try:
            goal,trace=authors.partnr(env.sim.pathfinder,original,rays,oid,lo,hi)
        finally:authors.source_functions=loader
        assert trace['tried']==old['detail']['tried'],(key,'author picks changed')
        assert (None if goal is None else goal.tolist())==old['run']['goal'],(key,'author goal changed')
        picks=[t[1] for t in trace['tried'] if t[0] and t[1] is not None]
    points=np.unique(np.array(allsamples,'f4').reshape(-1,3),axis=0)
    refs=np.asarray([v.agent_state.position for g in ep.goals for v in g.view_points],'f4')
    valid=reference_mask(env.sim.pathfinder,points,refs) if len(points) else []
    assert (not old['available']) or bool(valid)
    store_record(out,dict(key=key,instance=oid,points=points.tolist(),digest=hashlib.sha256(points.tobytes()).hexdigest(),
         raw_test_count=len(allsamples),unique_candidates=len(points),eligible_indices=valid,
         candidate_has_qualified=bool(valid),selected=old['selected'],hit=old['run']['success'],
         parent_trial_count=len(picks),same_return_verified=True))

