import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def check(d):
    from run import inputs,habitat,Experts,manifest,seed,np
    scene,ids=next(iter(manifest(d)['pilot'].items()))
    ds,cfg,maps,cam,geom=inputs(d,scene,ids)
    checked=0
    with habitat.Env(config=cfg,dataset=ds) as env:
        ep=ds.episodes[0];env.current_episode=ep;env.seed(seed(scene+'/'+ep.episode_id));env.reset()
        start=env.sim.get_agent_state().position
        ex=Experts(ROOT,d,scene,env.sim.pathfinder,maps,cam,geom)
        ex.check_fast=True;ex.checked=0
        ids=sorted(ex.categories[ep.object_category])
        island=env.sim.pathfinder.get_island(start)
        for oid in ids:
            if oid not in ex.faces:continue
            tri=ex.v[ex.f[ex.faces[oid]]]
            sd=seed('/'.join(map(str,(scene,'mt_eqa',oid,island))))
            old=ex.checked
            ex.view_proposal(oid,tri.min((0,1)),tri.max((0,1)),island,np.random.default_rng(sd))
            checked+=ex.checked>old
            if checked>=3:break
        assert checked>=1 and ex.checked>=1
        (ROOT/('view-parity-'+d+'.json')).write_text(json.dumps(dict(scene=scene,sets=checked,points=ex.checked)))
if __name__=='__main__':
    if len(sys.argv)>1:check(sys.argv[1])
    else:
        def work(d):
            subprocess.run(['bash',str(ROOT.parent/'mp3d-objectnav-transfer-v1/stage.sh'),__file__,d],check=True)
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(work,('hssd','mp3d')))
        full={d:json.loads((ROOT/('view-parity-'+d+'.json')).read_bytes()) for d in ('hssd','mp3d')}
        tmp=ROOT/'fast-view-parity.tmp'
        tmp.write_text(json.dumps(full));tmp.replace(ROOT/'fast-view-parity.json')
