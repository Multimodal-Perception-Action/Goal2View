"""Replay native candidate construction alone, with and without the island guard."""
import gzip,hashlib,json,math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_factor import get_manifest,load_inputs,record,Surface,habitat
from sampling import Pools,original_functions
def digest(value):
    pts,owners,*_=value
    return hashlib.sha256(pts.tobytes()+owners.tobytes()).hexdigest()
def audit(ds,scene):
    ids=get_manifest(ds)["pilot"][scene]
    ds_obj,cfg,maps,cam,(rays,v,f)=load_inputs(ds,scene,ids)
    simcfg=cfg.habitat.simulator
    funcs=original_functions();original=funcs["unoccluded_navmesh_snap"]
    audit=[];ret=0
    def guarded(pos,h,pf,backend,**kw):
        nonlocal ret
        p=original(pos,h,pf,backend,**kw)
        if p is None:return None
        a=np.asarray(p,dtype="f4")
        if not np.isfinite(a).all() or pf.get_island(a)!=kw["island_id"]:ret+=1;return None
        return p
    with habitat.Env(config=cfg,dataset=ds_obj) as e:
        e.current_episode=ds_obj.episodes[0];e.reset()
        s=Surface(e.sim.pathfinder,maps,scene,rays,cam,simcfg.forward_step_size,math.radians(simcfg.turn_angle),ROOT/"surface-cache"/ds)
        before=Pools(s,v,f);after=Pools(s,v,f);seen=set()
        for ep in ds_obj.episodes:
            island=s.pf.get_island(np.asarray(ep.start_position,"f4"));key=(ep.object_category,island)
            if key in seen:continue
            seen.add(key)
            funcs["unoccluded_navmesh_snap"]=original
            (left,notes),_=before.alternatives("habitat",*key)
            funcs["unoccluded_navmesh_snap"]=guarded
            (right,n2),_=after.alternatives("habitat",*key)
            archived=json.loads(gzip.decompress(record(ds,scene+"/"+ep.episode_id).read_bytes()))["pools"]["habitat"]
            assert digest(left)==digest(right)==archived["digest"] and notes["raw_unique"]==n2["raw_unique"]==archived["raw_unique"]
            audit.append(dict(category=key[0],island=key[1],raw_unique=notes["raw_unique"],returned=len(left[0]),sha256=digest(left)))
    assert ret==0
    (ROOT/"readout"/(ds+"-"+scene+"-guard-equivalence.json")).write_text(json.dumps(audit,indent=2)+"\n")
    print(ds,scene,len(audit),ret,flush=True)
if __name__=="__main__":audit(*sys.argv[1:])

