"""Post-hoc eligibility among near-shortest options, kept outside the running selector."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from replay_gate import *
from scipy.stats import rankdata


def inspect(scene):
    ids=jobs("mp3d","diagnose")[scene]
    ds,cfg,_,cam,(rays,_,_)=inputs("mp3d",scene,ids)
    rows=[]
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            raw=read_record("mp3d",key)
            entry,pts=candidate_input(raw)
            reset(env,ep,key)
            start=env.sim.get_agent_state().position
            pf=env.sim.pathfinder
            vis=visibility(rays,cam,pts,raw["instance"])
            old,cut,allowed=baseline(pf,start,pts,vis)
            d=distances(pf,start,pts)
            assert old==entry["methods"]["visibility"]["index"]
            labels=stored(BASE/"pools-exact"/"labels"/"mp3d"/(key+".json.gz"))["pools"]["dual"]
            assert labels["digest"]==entry["digest"]
            valid=np.intersect1d(allowed,labels["indices"])
            assert len(valid)
            extra=float(min(d[valid])-min(d[allowed]))
            near=d[valid]<=min(d[allowed])+cfg.habitat.simulator.forward_step_size+1e-6
            rows.append(dict(key=key,step_m=cfg.habitat.simulator.forward_step_size,
                       cheapest_valid_extra_m=extra,eligible_in_near=int(sum(near)),
                       recoverable_by_valid_selection=bool(near.any())))
    dump_csv(ROOT/"audit"/(scene+".csv"),rows)


if __name__=="__main__":inspect(sys.argv[1])

