"""Compare adaptive ray evaluation to frozen exhaustive 224-pixel scores."""
import json
import sys
import numpy as np
from episode import HERE,CROSS,Scorer,Surface,manifest,inputs,habitat,sha
from bounded_view import MTMaximum


def audit(dsname,scene):
    ids=manifest(dsname)['pilot'][scene]
    ds,cfg,maps,cam,(rays,v,f)=inputs(dsname,scene,ids)
    rows=0
    with habitat.Env(config=cfg,dataset=ds) as env:
        env.current_episode=ds.episodes[0]
        env.reset()
        h=cfg.habitat.simulator
        surf=Surface(env.sim.pathfinder,maps,scene,rays,cam,h.forward_step_size,np.deg2rad(h.turn_angle),
                     CROSS/'cache-route'/dsname)
        s=Scorer(surf,v,f,dsname)
        for cat in sorted({e.object_category for e in ds.episodes}):
            pts,owners,_,_=surf.goals(cat)
            eligible=[];scores=[]
            for oid in np.unique(owners):
                ix=np.flatnonzero(owners==oid)
                path=s.root/'mt_eqa_224'/(str(oid)+'-'+sha(np.ascontiguousarray(pts[ix]).tobytes())+'.npy')
                if path.exists():
                    eligible.append(ix);scores.extend(np.load(path))
            if not eligible: continue
            ix=np.concatenate(eligible)
            ref=np.asarray(scores)
            model=MTMaximum(s,pts[ix],owners[ix])
            rng=np.random.default_rng(1024)
            for subset in np.array_split(rng.permutation(len(ix)),max(1,len(ix)//70)):
                indices=np.sort(subset)
                for _ in range(3):
                    if not len(indices):break
                    winners=model.selectable(indices)
                    expected=indices[ref[indices]==ref[indices].max()]
                    assert np.array_equal(winners,expected),(cat,winners,expected)
                    indices=np.setdiff1d(indices,winners)
            for j in rng.choice(len(ix),min(len(ix),20),replace=False):
                model.evaluate(j,-1.)
                assert model.exact[j]==ref[j],(j,model.exact[j],ref[j])
            rows+=len(ix)
    assert rows>=100,(scene,rows)
    dest=HERE/'iou-checks'
    dest.mkdir(exist_ok=True)
    (dest/(dsname+'-'+scene+'.json')).write_text(json.dumps(dict(dataset=dsname,scene=scene,points=rows)))
    print(dsname,scene,rows,flush=True)

if __name__=='__main__':audit(*sys.argv[1:])
