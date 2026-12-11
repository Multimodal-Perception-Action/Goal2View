import importlib.util
from pathlib import Path
import numpy as np
from mesh_semantic_nav.types import GoalIntent,GoalRegion,Grid,RoutePlan

spec=importlib.util.spec_from_file_location('semantic_runner',Path(__file__).parents[1]/'scripts/run_semantic_language_pilot.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


def sample():
    expr={'op':'near','anchors':['table'],'distance':.75}
    task={'expected_status':'resolved','canonical_expression':expr,'floor':'0','oracle_key':'q','expected_region_status':'valid'}
    target=np.array([[False,True],[False,False]])
    oracle={f'q__{layer}':target.copy() for layer in ['semantic','standable','reachable']}
    grid=Grid((0.,0.),1.,np.ones((2,2),bool),np.zeros((2,2),bool))
    return task,expr,target,oracle,grid


def test_unreachable_is_separate_from_language_correctness():
    task,expr,target,oracle,grid=sample()
    oracle['q__reachable'][:]=False;task['expected_region_status']='no_known_route'
    region=GoalRegion(target,target,np.zeros_like(target),'0','v',{'table'},'no_known_route')
    plan=RoutePlan([],[],None,'0',0,0.,0.,False)
    result=runner.score(task,GoalIntent('resolved',expr),region,plan,oracle,grid)
    assert result['semantic_decision_correct']
    assert not result['protocol_route_eligible'] and not result['plan_found']


def test_wrong_endpoint_cannot_be_counted_as_success():
    task,expr,target,oracle,grid=sample()
    region=GoalRegion(np.ones_like(target),np.ones_like(target),np.ones_like(target),'0','v',{'table'},'valid')
    plan=RoutePlan([(0,0)],[(.5,.5)],(0,0),'0',0,0.,0.,False)
    result=runner.score(task,GoalIntent('resolved',expr),region,plan,oracle,grid)
    assert result['semantic_decision_correct'] and result['invalid_goal']
    assert not result['planned_goal_in_protocol_region']


def test_negative_wrong_plan_is_logged_not_silently_discarded():
    task,expr,target,oracle,grid=sample();task['expected_status']='needs_clarification';task['canonical_expression']=None
    plan=RoutePlan([(0,1)],[(1.5,.5)],(0,1),'0',0,0.,0.,False)
    result=runner.score(task,GoalIntent('resolved',expr),None,plan,oracle,grid)
    assert result['false_execution'] and not result['semantic_decision_correct']
