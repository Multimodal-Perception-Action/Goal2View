"""Matched-instance evaluation on serialized dual docking coordinates, episode by episode."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'fixed-completion-v1'))
from run_fixed import (raw_points, reset, validate_run, stored, store_record, manifest, pick,
                       sha, Surface, EndpointMap, Stance, should_rerank, baseline, engine,
                       execute_new, inputs, habitat, finite)
from common import seed
sys.path.extend([str(BASE / 'external-expert-stance-v1'), str(BASE / 'margin-detour-v1')])
from native_view import NativeViewExpert
from restricted_partnr import choose as partnr
from worth import worth_switching

METHODS = ('mapg','ok_robot','bim','mt_eqa_224','partnr_shared',
           'visible_shortest','rerank_always','rerank_conditional','rerank_margin')


def score_vectors(pool, oid, pts, cam, expert):
    triangles = pool.v[pool.f[pool.faces[oid]]]
    lo, hi = triangles.min((0,1)), triangles.max((0,1))
    center = (hi + lo) / 2
    dimensions = np.ptp(triangles.reshape(-1,3),axis=0).tolist()
    density = np.array([engine.score_point(p,center,dict(theta=0.,phi=0.,kappa=0.),1.,dimensions)
                        for p in pts])
    end = pool.grid_xy(center[[0,2]])
    ok = []
    for p in pts:
        pool.ok.is_occ = pool.grid(p[1])
        cell = pool.grid_xy(p[[0,2]])
        ok.append(pool.ok.compute_s1(end,cell)+pool.ok.compute_s2(end,cell,8,4)+pool.ok.compute_s3(cell,8,1))
    ok = np.asarray(ok)
    area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
    rng = np.random.default_rng((pool.seed + int(oid)) % 2**32)
    tri = triangles[rng.choice(len(triangles),256,p=area.astype(float)/area.sum(dtype=float))]
    u, v = np.sqrt(rng.random(256)), rng.random(256)
    samples = tri[:,0]*(1-u[:,None])+tri[:,1]*(u*(1-v))[:,None]+tri[:,2]*(u*v)[:,None]
    eyes = pts.copy()
    eyes[:,1] += cam[0]
    vis = pool.surface.rays.measure(eyes,oid,hfov=cam[1],vfov=cam[2])[0]
    bim = np.array([pool.bim_score(eye,center,samples,lo,hi,oid) for eye in eyes])
    mt, _ = expert.choose(pts,oid,lo,hi,cam[1],cam[2])
    assert all(np.isfinite(v).all() for v in (vis,bim,ok,density))
    best = dict(mapg=np.flatnonzero(density==density.max()), bim=np.flatnonzero(bim==bim.max()),
                ok_robot=np.flatnonzero(np.isclose(ok,ok.min(),rtol=0,atol=1e-8)))
    return lo, hi, center, vis, best, mt


def run(dsname, scene, phase):
    cross = BASE / 'pool-planner-cross-v1'
    destination = HERE / 'fixed' / 'episodes' / dsname
    ids = [i for i in manifest(dsname)[phase][scene] if not (destination/scene/(i+'.json.gz')).exists()]
    if not ids:
        return
    instances = json.loads((cross/'frozen'/(dsname+'-instances.json')).read_bytes())
    ds,cfg,maps,cam,(rays,vertices,faces) = inputs(dsname,scene,ids)
    h = cfg.habitat.simulator
    turn = math.radians(h.turn_angle)
    expert = NativeViewExpert(rays,224)
    cache = {}
    pool = None
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key = scene+'/'+ep.episode_id
            fname = key+'.json.gz'
            raw = stored(cross/'pools/episodes'/dsname/fname)
            oid = raw['instance']
            assert oid == instances[key] and raw['category']==ep.object_category and raw['key']==key
            entry = raw['pools']['dual']
            pts = raw_points(entry)
            pts.setflags(write=False)
            digest = sha(pts.tobytes())
            reset(env,ep,key)
            start = env.sim.get_agent_state().position.copy()
            initial = finite(env.get_metrics()['distance_to_goal'])
            assert initial==raw['initial'] and np.linalg.norm(start-raw['start'])<.001
            pf = env.sim.pathfinder
            if pool is None:
                surf = Surface(pf,maps,scene,rays,cam,h.forward_step_size,turn,HERE/'surface-cache'/dsname)
                pool = EndpointMap(surf,vertices,faces,int(sha(scene.encode())[:8],16))
                stance = Stance(pf,rays,cam,maps,scene,h.forward_step_size)
            selected = dict.fromkeys(METHODS)
            center = None
            detail = {}
            if len(pts):
                assert oid is not None
                if (oid,digest) not in cache:
                    cache[oid,digest] = score_vectors(pool,oid,pts,cam,expert)
                lo,hi,center,vis,best,mt = cache[oid,digest]
                for method,eligible in best.items():
                    selected[method] = pick(pf,start,pts,eligible)
                selected['mt_eqa_224'] = mt
                selected['partnr_shared'],detail['partnr'] = partnr(pf,start,rays,pts,oid,lo,hi,seed(key))
                old,cut,allowed = baseline(pf,start,pts,vis)
                for method in METHODS[-4:]:
                    selected[method]=old
                if old is not None:
                    proposal,info = stance.choose(start,pts,oid,cut,allowed,old)
                    selected['rerank_always']=proposal
                    support = info['old_support']
                    if should_rerank(support):
                        selected['rerank_conditional']=proposal
                        if worth_switching(support,info['new_support'],info['extra_m'],h.forward_step_size)[0]:
                            selected['rerank_margin']=proposal
            assert selected['visible_shortest']==entry['methods']['visibility']['index']
            assert selected['mapg']==entry['methods']['mapg']['index']
            assert digest==sha(pts.tobytes())
            tracks, trace_id = {}, {}
            for method,ix in selected.items():
                assert ix is None or 0 <= ix < len(pts)
                goal = pts[ix].copy() if ix is not None else None
                trace_key = sha(goal.tobytes()) if goal is not None else 'no_endpoint'
                if trace_key not in tracks:
                    reset(env,ep,key)
                    track=execute_new(env,goal,center,h.forward_step_size,turn)
                    validate_run(track,initial)
                    assert track['goal']==(goal.tolist() if goal is not None else None)
                    tracks[trace_key]=track
                trace_id[method]=trace_key
            # Outcome labels are available only after finishing every policy in this task.
            lab = stored(cross/'pools-exact/labels'/dsname/fname)
            refs = np.ascontiguousarray([v.agent_state.position for g in ep.goals for v in g.view_points],dtype='f4')
            assert sha(refs.tobytes())==lab['reference_hash'] and digest==lab['pools']['dual']['digest']
            prior = stored(BASE/'fixed-completion-v1/episodes'/dsname/fname)
            assert digest==prior['pools']['dual']['digest'] and oid==prior['instance']
            for method,legacy in [('mapg','dual/mapg'),('visible_shortest','dual/visibility')]:
                assert selected[method]==prior['selected'][legacy]
            mask = lab['pools']['dual']['indices']
            result = dict(key=key,instance=oid,category=ep.object_category,start=start.tolist(),initial=initial,
                          digest=digest,points=pts.tolist(),eligible=mask,selected=selected,tracks=tracks,
                          trace_id=trace_id,detail=detail)
            store_record(destination/fname,result)
            print(key,len(pts),len(tracks),flush=True)


if __name__=='__main__':
    import fcntl
    dsname, scene, phase = sys.argv[1:]
    lock_dir = HERE / 'fixed' / 'scene-locks' / dsname
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir/(scene+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(dsname,scene,phase)
