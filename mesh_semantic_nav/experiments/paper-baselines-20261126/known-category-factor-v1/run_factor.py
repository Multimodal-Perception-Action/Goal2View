"""Known category 2x2: placement source by physical-pose visibility veto."""
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"pool-planner-cross-v1"
sys.path.insert(0,str(BASE))
from common import E, atomic, manifest, seed, sha, validate_run
from run_scene import Surface, finite, habitat, habitat_sim, inputs as standard_inputs
from nav3d import Navigator
from sampling import Pools
from scipy.spatial import cKDTree
from collections import defaultdict

GROUPS={"A":("habitat",False),"B":("habitat",True),"C":("dual",False),"D":("dual",True)}
def input_module():
    if os.environ.get("CATEGORY_FACTOR_ADAPTER"):
        import importlib
        return importlib.import_module(os.environ["CATEGORY_FACTOR_ADAPTER"])

def load_inputs(ds,scene,ids):
    adapter=input_module()
    return adapter.inputs(ds,scene,ids) if adapter else standard_inputs(ds,scene,ids)

def get_manifest(ds):
    adapter=input_module()
    return adapter.manifest(ds) if adapter else manifest(ds)

def record(ds,key):
    return ROOT/"episodes"/ds/(key+".json.gz")

class CandidateSurface:
    """Delegate sensor/map metadata and bind the single immutable candidate pool."""
    def __init__(self,source,pool):self.source,self.pool=source,pool
    def goals(self,category):return self.pool
    def __getattr__(self,name):return getattr(self.source,name)

class StopSwitch(Navigator):
    def __init__(self,sim,surface,category,verification):
        super().__init__(sim,surface,category)
        self.verification=verification
        self.stop_candidate=None
    def act(self):
        pos,_=self.pose()
        near=[j for j in self.cells.get(self.cell(pos),()) if j not in self.rejected and abs(self.pts[j,1]-pos[1])<=.12]
        if near:
            nearest=min(near,key=lambda j:abs(self.pts[j,1]-pos[1]))
            if not self.verification:
                self.stop_candidate=int(nearest)
                return self.stop("reached_region_without_veto")
        act=super().act()
        if act=="STOP" and self.stop_reason=="confirmed_visible_region":
            self.stop_candidate=int(nearest)
        return act

def episode_run(env,actor):
    start=env.sim.get_agent_state().position
    pos=[start.tolist()];acts=[]
    while not env.episode_over:
        action=actor.act()
        env.step(action.lower())
        acts.append({"STOP":0,"MOVE_FORWARD":1,"TURN_LEFT":2,"TURN_RIGHT":3}[action])
        pos.append(env.sim.get_agent_state().position.tolist())
    metrics=env.get_metrics()
    return dict(success=int(metrics["success"]),spl=finite(metrics["spl"]),final=finite(metrics["distance_to_goal"]),
                length_m=float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()),positions=pos,actions=acts,
                reason=actor.stop_reason,plans=actor.trace,goal_index=actor.goal,stop_candidate=actor.stop_candidate,
                vetoed=len(actor.rejected))

def exact_labels(ep,pts,pf,tables):
    refs=np.asarray([v.agent_state.position for g in ep.goals for v in g.view_points],dtype="f4")
    digest=sha(refs.tobytes())
    if digest not in tables:
        query=habitat_sim.MultiGoalShortestPath()
        query.requested_ends=refs
        tables[digest]=query,{}
    query,cache=tables[digest]
    out=[]
    for i,p in enumerate(pts):
        key=p.tobytes()
        if key not in cache:
            query.requested_start=p
            cache[key]=bool(pf.find_path(query) and query.geodesic_distance<.1)
        if cache[key]:out.append(i)
    return out

def run(dsname,scene,phase,groups=None):
    groups=groups or GROUPS
    required={name for name,_ in groups.values()}
    assert required=={"habitat","dual"}
    ids=[i for i in get_manifest(dsname)[phase][scene] if not record(dsname,scene+"/"+i).exists()]
    if not ids:return
    ds,cfg,maps,cam,(rays,verts,faces)=load_inputs(dsname,scene,ids)
    pools=None
    tables={}
    simcfg=cfg.habitat.simulator
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            current=dict(key=key,category=ep.object_category,methods={},pools={})
            for label,(name,veto) in groups.items():
                env.current_episode=ep
                env.seed(seed(key));env.reset()
                start=env.sim.get_agent_state().position
                assert np.linalg.norm(start-ep.start_position)<.01
                initial=finite(env.get_metrics()["distance_to_goal"])
                if pools is None:
                    # Copy frozen cache if available; build any missing categories in this run only.
                    s=Surface(env.sim.pathfinder,maps,scene,rays,cam,simcfg.forward_step_size,
                              math.radians(simcfg.turn_angle),ROOT/"surface-cache"/dsname)
                    pools=Pools(s,verts,faces)
                island=pools.surface.pf.get_island(start.astype("f4"))
                t=time.perf_counter()
                (pool,probe),cache_hit=pools.alternatives(name,ep.object_category,island)
                elapsed=time.perf_counter()-t
                pts,owners,areas,_=pool
                digest=sha(pts.tobytes()+owners.tobytes())
                if name not in current["pools"]:
                    current["pools"][name]=dict(digest=digest,points=pts.tolist(),owners=owners.tolist(),
                        prep_s=elapsed,cached=cache_hit,**probe)
                else:assert current["pools"][name]["digest"]==digest
                current.setdefault("initial",initial);assert initial==current["initial"]
                actor=StopSwitch(env.sim,CandidateSurface(pools.surface,pool),ep.object_category,veto)
                tick=time.perf_counter()
                run=episode_run(env,actor)
                run["execution_s"]=time.perf_counter()-tick
                run["digest"]=digest
                validate_run(run,initial)
                current["methods"][label]=run
            assert current["pools"]["dual"]["eligible_ids"]==current["pools"]["habitat"]["eligible_ids"]
            # Scorer invoked after all four episodes have closed.
            for source,p in current["pools"].items():
                pts=np.asarray(p["points"],dtype="f4").reshape(-1,3)
                good=exact_labels(ep,pts,env.sim.pathfinder,tables)
                p["good_indices"]=good
                for lab,(name,_) in groups.items():
                    if name!=source:continue
                    r=current["methods"][lab]
                    idx=r["stop_candidate"] if r["stop_candidate"] is not None else r["goal_index"]
                    r["selected"]=bool(idx in good)
            atomic(record(dsname,key),gzip.compress(json.dumps(current,allow_nan=False).encode(),compresslevel=2))
            print(key,{k:r["success"] for k,r in current["methods"].items()},flush=True)

if __name__=="__main__":run(*sys.argv[1:])

