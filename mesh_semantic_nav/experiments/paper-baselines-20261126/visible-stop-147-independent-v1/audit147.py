"""Evaluator-only replay, without feeding annotations or retrospective labels to a policy."""
import sys, math, json
import numpy as np
from context147 import *

class References:
    def __init__(self,pf,goals):
        self.pf=pf
        self.by={int(g.object_id):np.asarray([v.agent_state.position for v in g.view_points],'f4') for g in goals if g.view_points}
        self.paths={}
        self.refs={-1:np.concatenate(list(self.by.values())),**self.by}
        for oid,pts in self.refs.items():
            q=habitat_sim.MultiGoalShortestPath();q.requested_ends=pts;self.paths[oid]=q
        self.cache={}
    def dist(self,p,oid=-1):
        if oid not in self.paths:return None
        p=np.asarray(p,'f4');k=(oid,p.tobytes())
        if k not in self.cache:
            q=self.paths[oid];q.requested_start=p
            self.cache[k]=float(q.geodesic_distance) if self.pf.find_path(q) and math.isfinite(q.geodesic_distance) else None
        return self.cache[k]

def hit(d):return d is not None and d<.1
def run(scene):
    keys=[k for k in json.loads((ROOT/'freeze.json').read_bytes())['diagnose'] if k.split('/')[0]==scene]
    keys=[k for k in keys if not (ROOT/'audit'/(k+'.json.gz')).exists()]
    if not keys:return
    ds,cfg,params=geometry('mp3d',scene,[k.split('/')[1] for k in keys])
    refs={}
    with habitat.Env(config=cfg,dataset=ds) as env:
        surf=Surface(env.sim.pathfinder,*params)
        for ep in ds.episodes:
            key=scene+'/'+ep.episode_id; category=ep.object_category
            u=archived('mp3d',key);m=mapg('mp3d',key)
            reset(env,ep,key)
            if category not in refs:refs[category]=References(env.sim.pathfinder,ep.goals)
            ref=refs[category];actor=Navigator(env.sim,surf,category)
            observed={}
            for side,t in [('ours',u),('mapg',m)]:
                reset(env,ep,key);dscores=[];own_stop=None
                for step,action in enumerate(t['actions']):
                    p=env.sim.get_agent_state().position
                    assert np.linalg.norm(p-t['positions'][step])<.001
                    dscores.append(finite(env.get_metrics()['distance_to_goal']))
                    if side=='ours':
                        if step==len(t['actions'])-1:
                            actual,_=actor.pose()
                            near=[j for j in actor.cells.get(actor.cell(actual),()) if j not in actor.rejected and abs(actor.pts[j,1]-actual[1])<=.12]
                            assert near
                            own_stop=int(actor.owners[min(near,key=lambda j:abs(actor.pts[j,1]-p[1]))])
                        assert actor.act().lower()==action,(key,step)
                    env.step(action)
                metrics=env.get_metrics();p=env.sim.get_agent_state().position.copy()
                assert env.episode_over and np.linalg.norm(p-t['positions'][-1])<.001
                assert int(metrics['success'])==t['success'] and abs(metrics['spl']-t['spl'])<1e-5 and abs(metrics['distance_to_goal']-t['final'])<.001
                observed[side]=dict(final=t['final'],min_distance=min(x for x in dscores if x is not None),scoring_steps=[i for i,d in enumerate(dscores) if hit(d)],
                    stop_oid=own_stop if side=='ours' else m['goal']['oid'],oid_final_plan=(t['plans'][-1]['object_id'] if side=='ours' and t['plans'] else None),
                    steps=len(t['actions']),length=t['length_m'])
            us=observed['ours']; oid=us['stop_oid']; mid=m['goal']['oid']; pf=env.sim.pathfinder
            island=pf.get_island(np.array(u['positions'][0],'f4'))
            inds=np.flatnonzero(actor.islands==island); own=inds[actor.owners[inds]==oid]
            own_matching=sum(hit(ref.dist(actor.pts[i],oid)) for i in own)
            own_any=sum(hit(ref.dist(actor.pts[i])) for i in own)
            any_witness=next((int(i) for i in inds if hit(ref.dist(actor.pts[i]))),None)
            refs_on_island=sum(pf.get_island(p)==island for p in ref.by.get(oid,[]))
            goal=u['plans'][-1] if u['plans'] else None
            pd=ref.dist(goal['endpoint']) if goal else None
            gd=ref.dist(m['goal']['point'])
            stop_to_plan=float(np.linalg.norm(np.array(goal['endpoint'])-u['positions'][-1])) if goal else None
            if oid not in ref.by:why='instance_without_official_view'
            elif not refs_on_island:why='instance_no_reachable_reference'
            elif not own_any:why='no_scoring_candidate_for_stop_instance'
            elif hit(pd):why='planned_point_scores_executed_stop_misses'
            elif us['scoring_steps']:why='passed_scoring_pose_ended_outside'
            else:why='scoring_candidate_available_but_not_selected'
            row=dict(key=key,category=category,ours=us,mapg=observed['mapg'],same_instance=oid==mid,
                instance_in_goal_set=oid in ref.by,refs_on_island=int(refs_on_island),same_instance_points=int(len(own)),
                same_instance_own_ref_hits=own_matching,same_instance_any_ref_hits=own_any,category_has_scoring_candidate=any_witness is not None,
                planned_point_distance=pd,mapg_planned_distance=gd,actual_vs_plan_m=stop_to_plan,attribution=why,
                stop_position=u['positions'][-1],mapg_stop_position=m['positions'][-1])
            write(ROOT/'audit'/(key+'.json.gz'),row)
    print(scene,len(keys),flush=True)
if __name__=='__main__':run(sys.argv[1])
