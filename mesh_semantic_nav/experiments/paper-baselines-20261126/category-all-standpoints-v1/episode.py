"""One building per process. Policy inputs exclude all evaluation viewpoints."""
import gzip
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
E=HERE.parent
CROSS=E/'pool-planner-cross-v1'
OLD=E/'shared-dual-endpoints-v1'
sys.path.insert(0,str(CROSS))
from common import atomic, manifest, seed, sha, validate_run
from run_scene import inputs, habitat, Surface, finite
sys.path[:0]=[str(OLD),str(E/'external-expert-stance-v1'),str(E/'known-mesh-external-v1/mapg_component')]
from policies import Scorer, Navigator, RankedNavigator

METHODS={'fast':('ours','mapg','ok_robot','bim','partnr_shared'),'view':('mt_eqa_224',),'verify':('mt_eqa_224',)}
ACTIONS={'stop':0,'move_forward':1,'turn_left':2,'turn_right':3}


def perform(env,actor,initial):
    actions=[]
    positions=[env.sim.get_agent_state().position.tolist()]
    while not env.episode_over:
        action=actor.act().lower()
        env.step(action)
        actions.append(ACTIONS[action])
        positions.append(env.sim.get_agent_state().position.tolist())
    m=env.get_metrics()
    r=dict(success=int(m['success']),spl=finite(m['spl']),final=finite(m['distance_to_goal']),
           length_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),
           actions=actions,positions=positions,reason=actor.stop_reason,plans=actor.trace)
    validate_run(r,initial)
    return r


def run(lane,dsname,scene,phase):
    out=HERE/lane/'episodes'/dsname/scene
    wanted=[i for i in manifest(dsname)[phase][scene] if not (out/(i+'.json.gz')).is_file()]
    if not wanted:return
    ds,cfg,maps,cam,(rays,vertices,faces)=inputs(dsname,scene,wanted)
    settings=cfg.habitat.simulator
    surf=None
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+'/'+ep.episode_id
            results={}
            for method in METHODS[lane]:
                env.current_episode=ep
                env.seed(seed(key))
                env.reset()
                start=env.sim.get_agent_state().position.copy()
                assert np.linalg.norm(start-ep.start_position)<.01
                initial=finite(env.get_metrics()['distance_to_goal'])
                if surf is None:
                    surf=Surface(env.sim.pathfinder,maps,scene,rays,cam,settings.forward_step_size,
                                 math.radians(settings.turn_angle),CROSS/'cache-route'/dsname)
                    scorer=Scorer(surf,vertices,faces,dsname)
                    scorer.validated_view_search=((lane=='verify' or (lane=='view' and phase=='full')) and all(
                        (HERE/'iou-checks'/name).is_file() for name in
                        ('hssd-106879080_174887211.json','mp3d-2azQ1b91cZZ.json')))
                actor=(Navigator(env.sim,surf,ep.object_category) if method=='ours' else
                       RankedNavigator(env.sim,surf,ep.object_category,method,scorer,key))
                available=actor.islands==surf.pf.get_island(start.astype('f4'))
                points,owners=actor.pts[available],actor.owners[available]
                h=sha(np.ascontiguousarray(points).tobytes()+np.ascontiguousarray(owners).tobytes())
                if not results:
                    digest=h
                assert h==digest
                results[method]=perform(env,actor,initial)
            with gzip.open(OLD/'highest/episodes'/dsname/(key+'.json.gz')) as stream:
                archived=json.load(stream)
            assert (h==archived['candidate_digest'] and len(points)==archived['count'] and
                    start.tolist()==archived['start'] and initial==archived['initial'])
            if 'ours' in results:
                a,b=results['ours'],archived['methods']['detour']
                assert a['actions']==b['actions'] and a['success']==b['success'] and a['spl']==b['spl']
            rec=dict(key=key,category=ep.object_category,initial=initial,start=start.tolist(),digest=h,
                     candidates=len(points),instances=len(np.unique(owners)),methods=results)
            atomic(out/(ep.episode_id+'.json.gz'),gzip.compress(json.dumps(rec,allow_nan=False).encode(),2))
            print(key,{m:x['success'] for m,x in results.items()},flush=True)

if __name__=='__main__':
    import fcntl
    lane,dsname,scene,phase=sys.argv[1:]
    if lane=='view' and phase=='full':
        folder=HERE/'view'/'scene-lock'/dsname
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/(scene+'.lock')).open('a') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX)
            run(lane,dsname,scene,phase)
    else:
        run(lane,dsname,scene,phase)
