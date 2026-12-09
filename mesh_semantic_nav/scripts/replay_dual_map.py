"""Compare the same check budget across fixed, viewpoint-gated fixtures."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from mesh_semantic_nav.fixtures import MeshBuilder, fixture_profile
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.revalidation import Check, Finding, Revalidation, route_length
from mesh_semantic_nav.types import Floor, GoalIntent, Grid


POLICIES=('periodic','union','decision')
CASES=('primary_closed','alternate_clear','target_moved','occluded','pose_offset','fully_blocked','wrong_floor')


def scenario(case,policy):
    b=MeshBuilder()
    b.box('chair',[3.75,1.05,.25],[.18,.18,.50],properties={'movable':True})
    bundle=b.bundle([Floor('0',0.,[])])
    free=np.ones((20,45),bool)
    free[:,20]=False
    portals=[(5,20),(14,20)]
    for cell in portals: free[cell]=True
    grid=Grid((0.,0.),.1,np.ones_like(free),~free)
    if case in {'alternate_clear','fully_blocked'}:
        for cell in portals: grid.dynamic_blocked[cell]=True
    checks=[Check('a-side','0',grid.xy((14,15)),0.,(portals[1],)),
            Check('b-direct','0',grid.xy((5,15)),0.,(portals[0],)),
            Check('c-chair','0',grid.xy((10,17)),0.,entity='chair',alternative_xy=(3.25,1.31))]
    responses={'a-side':('clear',None),'b-direct':('blocked',None),'c-chair':('present',None)}
    if case=='fully_blocked': responses['a-side']=('blocked',None)
    if case=='target_moved': responses['c-chair']=('moved',(3.4,1.05))
    if case=='occluded': responses['c-chair']=('absent',None)
    if case=='pose_offset': responses['c-chair']=('moved',(3.4,1.05))
    if case=='wrong_floor': responses['c-chair']=('absent',None)
    selected=[]

    def observe(check,obs,pose,_):
        if check.id not in selected or np.linalg.norm(np.subtract(pose[:2],check.xy)) > .11:
            raise ValueError('Observation requested from a viewpoint not reached')
        state,xy=responses[check.id]
        coverage=.3 if case=='occluded' and check.entity else 1.
        return Finding(check.id,obs.frame_id,obs.timestamp,tuple(pose),state,coverage,xy,
                       '1' if case=='wrong_floor' and check.entity else '0',
                       not (case=='pose_offset' and check.entity))

    review=Revalidation(checks,observe,policy)
    compiler=RegionCompiler(bundle,fixture_profile(),True)
    intent=GoalIntent('resolved',{'op':'near','anchors':['chair'],'distance':.20,'floor':'0'})
    # The initial suspicion is observable. All four semantic conditions give
    # the same ambiguous signal before a viewpoint is reached.
    trigger = ('c-chair' if case in {'target_moved','occluded','pose_offset','wrong_floor'} else None)
    return grid,compiler,intent,review,responses,selected,trigger


def run_case(case,policy):
    grid,compiler,intent,review,expected,selected,trigger=scenario(case,policy)
    start=(5,8)
    measured=0.
    estimated_time=2. if policy=='periodic' else 0.
    log=[]
    plan=RegionPlanner().plan(grid,compiler.compile(intent,grid,start),start)
    for _ in range(review.max_checks):
        position=np.r_[grid.xy(start),0.]
        result=review.select(grid,start,position,intent,plan,compiler)
        if result is None: break
        check,path,impact=result
        selected.append(check.id)
        measured+=route_length(grid,path)
        estimated_time+=route_length(grid,path)/.18
        start=path[-1]
        state='unknown'
        for sample,yaw in enumerate((0.,.12)):
            estimated_time+=.55
            view=(*check.xy,yaw)
            finding=review.observe(check,SimpleNamespace(frame_id=f'{check.id}-{sample}',timestamp=estimated_time),
                                   view,compiler.bundle)
            state,ids=review.confirm(check,finding,compiler,grid,estimated_time)
            if state != 'unknown':
                compiler.invalidate(ids)
                if check.cells:
                    for cell in check.cells: grid.dynamic_blocked[cell]=state=='blocked'
                    grid.version+=1
                break
        review.finish(check,estimated_time,state)
        plan=RegionPlanner().plan(grid,review.compile(compiler,grid,start,intent),start)
        log.append({'check':check.id,'impact':impact,'state':state,'route_found':bool(plan.cells),'time_s':estimated_time})
        if plan.cells and (trigger is None or trigger in review.completed):
            break
    true_grid, true_compiler, true_intent, _, _, _, _=scenario(case,policy)
    if case=='target_moved':
        Revalidation.translate(true_compiler.bundle,'chair',(3.75,1.05),expected['c-chair'][1])
    for check in review.checks:
        for cell in check.cells:
            true_grid.dynamic_blocked[cell]=expected[check.id][0]=='blocked'
    exact=true_compiler.compile(true_intent,true_grid,start)
    valid=bool(plan.cells and exact.reachable[plan.goal] and all(true_grid.free[c] for c in plan.cells))
    return {'case':case,'policy':policy,'observed_trigger':trigger,'checks':len(selected),'checks_log':log,'extra_path_m':measured,
            'recovery_time_model_s':estimated_time,'correct_plan':valid,
            'false_accept':bool(plan.cells and not valid),'false_reject':bool(exact.reachable.any() and not plan.cells),
            'map_revisions':[asdict(x) for x in review.revisions]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[run_case(case,policy) for case in CASES for policy in POLICIES]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump({'source':'deterministic viewpoint-gated fixture, no physics', 'results':rows},stream,indent=2)
    for policy in POLICIES:
        branch=[x for x in rows if x['policy']==policy]
        print(json.dumps({'policy':policy,'checks':sum(x['checks'] for x in branch),
                          'valid':sum(x['correct_plan'] for x in branch),
                          'wrong':sum(x['false_accept'] for x in branch),
                          'false_reject':sum(x['false_reject'] for x in branch)}))


if __name__=='__main__':
    main()
