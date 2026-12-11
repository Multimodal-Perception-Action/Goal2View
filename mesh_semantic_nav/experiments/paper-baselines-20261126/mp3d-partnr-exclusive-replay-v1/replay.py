"""Independent Habitat replays and diagnostic interventions, frozen original controllers."""
from pathlib import Path
import sys
import json
import math
import gzip
import numpy as np

ROOT=Path(__file__).resolve().parent
CAT=ROOT.parent/'category-all-standpoints-v1'
sys.path.insert(0,str(CAT))
from episode import inputs,habitat,Surface,Scorer,Navigator,RankedNavigator,CROSS,seed,finite,sha,atomic,validate_run,ACTIONS
import habitat_sim
from dual_map.hssd_policy import wrap

O='ours'
P='partnr_shared'


class AuditActor(RankedNavigator):
    def __init__(self,sim,surf,cat,method,scorer,key,owner=None,force=None,guard=False):
        super().__init__(sim,surf,cat,method,scorer,key)
        self.owner,self.force,self.guard=owner,force,guard
        self.calls=self.rejections=self.deferred=0
        self.clock=0
        self.stop_owner=None

    def near_id(self,pos):
        ids=[i for i in self.cells.get(self.cell(pos),()) if i not in self.rejected and abs(self.pts[i,1]-pos[1])<=.12]
        return min(ids,key=lambda i:abs(self.pts[i,1]-pos[1])) if ids else None

    def reject(self,ids):
        self.rejections+=1
        current=self.cells
        try:
            self.cells=getattr(self,'all_cells',current)
            return super().reject(ids)
        finally:
            self.cells=current

    def plan(self,pos):
        self.calls+=1
        saved=self.islands
        try:
            if self.owner is not None:
                self.islands=np.where(self.owners==self.owner,saved,-2147483648)
            if self.force is not None and self.calls==1:
                self.islands=np.full_like(saved,-2147483648)
                self.islands[self.force]=saved[self.force]
                ok=Navigator.plan(self,pos)
                assert ok and self.goal==self.force
            elif self.method==O:
                ok=Navigator.plan(self,pos)
            else:
                ok=RankedNavigator.plan(self,pos)
            if ok:
                self.trace[-1].update(step=self.clock,idx=int(self.goal))
            return ok
        finally:
            self.islands=saved

    def act(self):
        action=super().act()
        if action=='STOP' and self.stop_reason=='confirmed_visible_region':
            pos,_=self.pose()
            near=self.near_id(pos)
            assert near is not None
            self.stop_owner=int(self.owners[near])
            # Intervention only: bypass a positive en-route STOP and continue following the
            # current plan for this step. Preserve all subsequent STOP opportunities.
            if self.guard and self.goal is not None and np.linalg.norm(pos-self.pts[self.goal])>.10:
                self.deferred+=1
                self.stop_owner=self.stop_reason=None
                saved=self.cells
                try:
                    self.all_cells=saved
                    self.cells={}
                    action=super().act()
                finally:
                    self.cells=saved
                    del self.all_cells
        return action


def execute(env,ep,key,scorer,surf,method,initial,**opt):
    env.current_episode=ep;env.seed(seed(key));env.reset()
    actor=AuditActor(env.sim,surf,ep.object_category,method,scorer,key,**opt)
    assert initial==finite(env.get_metrics()['distance_to_goal'])
    distances=[initial];positions=[env.sim.get_agent_state().position.tolist()];actions=[]
    while not env.episode_over:
        actor.clock=len(actions)
        a=actor.act().lower();env.step(a)
        actions.append(ACTIONS[a]);positions.append(env.sim.get_agent_state().position.tolist())
        distances.append(finite(env.get_metrics()['distance_to_goal']))
    metrics=env.get_metrics()
    r=dict(success=int(metrics['success']),spl=finite(metrics['spl']),final=finite(metrics['distance_to_goal']),
           actions=actions,positions=positions,distances=distances,
           length_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),
           reason=actor.stop_reason,plans=actor.trace,stop_owner=actor.stop_owner,
           plan_calls=actor.calls,rejections=actor.rejections,stalls=actor.stalls,deferred=actor.deferred)
    validate_run(r,initial)
    return r,actor


def verify(orig,rerun):
    for k in ('success','spl','reason','actions','final','positions'):
        assert orig[k]==rerun[k],k
    arch=[(p['object_id'],p['endpoint']) for p in orig['plans']]
    assert arch==[(p['object_id'],p['endpoint']) for p in rerun['plans']]


def info(track,actor,refs,pf,scorer):
    ref=habitat_sim.MultiGoalShortestPath()
    ref.requested_ends=refs
    def gd(xyz):
        ref.requested_start=np.asarray(xyz,'f4')
        return float(ref.geodesic_distance) if pf.find_path(ref) else None
    def near(x):
        return x is not None and x<.1
    dist=track['distances']
    assert abs(gd(track['positions'][-1])-track['final'])<.0002
    def pose_info(plan):
        xyz=np.asarray(plan['endpoint'],'f4')
        index=plan['idx']; oid=plan['object_id']
        assert np.array_equal(actor.pts[index],xyz) and actor.owners[index]==oid
        lo,hi,center,*_=scorer.geometry(oid)
        vec=np.maximum(np.maximum(lo-xyz,xyz-hi),0)
        cam=actor.surface.camera
        eye=xyz.copy();eye[1]+=cam[0]
        q=float(actor.surface.rays.measure(eye,oid,hfov=cam[1],vfov=cam[2])[0][0])
        return dict(oid=oid,idx=index,xyz=xyz.tolist(),official_m=gd(xyz),step=plan['step'],
                    planned_m=plan['geodesic_m'],center_xz_m=float(np.linalg.norm((xyz-center)[[0,2]])),
                    box_xz_m=float(np.linalg.norm(vec[[0,2]])),visible_fraction=q)
    plans=track['plans']
    first=pose_info(plans[0]) if plans else None
    last=pose_info(plans[-1]) if plans else None
    finalpos=np.asarray(track['positions'][-1])
    reason=track['reason'] or ('step_limit' if len(track['actions'])==500 else 'unrecorded')
    reachable_times=[i for i,d in enumerate(dist) if near(d)]
    finite_d=[d for d in dist if d is not None]
    return dict(success=track['success'],spl=track['spl'],final_m=track['final'],length_m=track['length_m'],
            first=first,last=last,plans=len(plans),actions=len(track['actions']),reason=reason,first_good=bool(first and near(first['official_m'])),
            last_good=bool(last and near(last['official_m'])),ever_in_range=bool(reachable_times),
            first_in_range=reachable_times[0] if reachable_times else None,min_route_m=min(finite_d) if finite_d else None,
            last_goal_gap_m=float(np.linalg.norm(finalpos-last['xyz'])) if last else None,
            stop_owner=track['stop_owner'],stalls=track['stalls'],rejections=track['rejections'],deferred=track['deferred'])


def run(scene):
    ids=json.loads((ROOT/'manifest.json').read_bytes())['jobs'][scene]
    out=ROOT/'episodes'/scene
    wanted=[i for i in ids if not (out/(i+'.json.gz')).exists()]
    if not wanted:return
    ds,cfg,maps,cam,(rays,v,f)=inputs('mp3d',scene,wanted)
    h=cfg.habitat.simulator;surf=None
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+'/'+ep.episode_id
            env.current_episode=ep;env.seed(seed(key));env.reset()
            if surf is None:
                surf=Surface(env.sim.pathfinder,maps,scene,rays,cam,h.forward_step_size,math.radians(h.turn_angle),CROSS/'cache-route/mp3d')
                scorer=Scorer(surf,v,f,'mp3d')
            with gzip.open(CAT/'fast/episodes/mp3d'/(key+'.json.gz')) as file:old=json.load(file)
            initial=old['initial']
            methods={};actual={};actors={}
            for method in (O,P):
                tr,actor=execute(env,ep,key,scorer,surf,method,initial)
                verify(old['methods'][method],tr)
                actual[method]=tr;actors[method]=actor
                avail=actor.islands==surf.pf.get_island(np.array(old['start'],'f4'))
                assert sha(actor.pts[avail].tobytes()+actor.owners[avail].tobytes())==old['digest']
                methods[method]=(tr,actor)
            def first(m):
                p=actual[m]['plans']
                return (p[0]['object_id'],p[0]['idx']) if p else (None,None)
            # Replan and STOP stay live in the two forced-first-endpoint arms.
            for target,source in ((O,P),(P,O)):
                _,idx=first(source)
                if idx is not None:
                    methods['swap_first_'+target]=execute(env,ep,key,scorer,surf,target,initial,force=idx)
            # Cross object identity with within-object stance rule. Only the planner is
            # restricted; the official shared category STOP map remains intact.
            for label,source in (('obj_o',O),('obj_p',P)):
                owner,_=first(source)
                if owner is None:continue
                for m in (O,P):
                    ident=label+'_'+m
                    if label=='obj_p' and first(O)[0]==owner:methods[ident]=methods['obj_o_'+m]
                    else:methods[ident]=execute(env,ep,key,scorer,surf,m,initial,owner=owner)
            loser=O if actual[P]['success'] else P
            if actual[loser]['reason']=='confirmed_visible_region':
                methods['defer_enroute_stop']=execute(env,ep,key,scorer,surf,loser,initial,guard=True)
            # The policy and all interventions have finished before scoring the proposals.
            refs=np.ascontiguousarray([v.agent_state.position for g in ep.goals for v in g.view_points],dtype='f4')
            summaries={name:info(tr,act,refs,surf.pf,scorer) for name,(tr,act) in methods.items()}
            traces={name:tr for name,(tr,act) in methods.items()}
            aa,bb=[actual[m]['actions'] for m in (O,P)]
            ix=next((i for i,(a,b) in enumerate(zip(aa,bb)) if a!=b),min(len(aa),len(bb)))
            rec=dict(key=key,category=ep.object_category,initial=initial,loser=loser,
                     candidate_hash=old['digest'],first_action_difference=ix,summary=summaries,traces=traces)
            atomic(out/(ep.episode_id+'.json.gz'),gzip.compress(json.dumps(rec,allow_nan=False).encode(),2))
            print(key,loser,summaries[loser]['reason'],flush=True)

if __name__=='__main__':run(sys.argv[1])
