import json
import numpy as np
import pytest
from mesh_semantic_nav.fixtures import room,fixture_profile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.types import GoalIntent
from mesh_semantic_nav.agent import NavigationTools
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.language import checked_intent,GPTClient,BudgetLedger,BudgetExhausted
from mesh_semantic_nav.annotations import import_annotations


def test_geometry_revision_updates_primitive_dependencies():
    b=room(); profile=fixture_profile(); g=build_grid(b,'0',profile,.1)
    indexed=RegionCompiler(b,profile,True); exact=RegionCompiler(b,profile)
    intent=GoalIntent('resolved',{'op':'near','anchors':['chair'],'distance':.3})
    old=indexed.compile(intent,g,(1,1)).semantic
    transform=np.eye(4); transform[0,3]=1.
    b.revise_entity('chair',transform=transform); indexed.invalidate(['chair'])
    new=indexed.compile(intent,g,(1,1)).semantic
    assert not np.array_equal(old,new)
    assert np.array_equal(new,exact.compile(intent,g,(1,1)).semantic)


def test_index_reload_and_robot_version_guard(tmp_path):
    b=room(); p=fixture_profile(); g=build_grid(b,'0',p,.1)
    c=RegionCompiler(b,p,True); intent=GoalIntent('resolved',{'op':'near','anchors':['table']})
    expected=c.compile(intent,g,(2,2)); c.save_index(tmp_path/'index')
    other=RegionCompiler(b,p,True); other.load_index(tmp_path/'index')
    assert np.array_equal(other.compile(intent,g,(2,2)).semantic,expected.semantic) and other.hits==1
    p.margin+=.01
    with pytest.raises(ValueError): other.load_index(tmp_path/'index')


def test_tools_reject_arbitrary_execution_and_no_geometry_exfiltration():
    b=room(); profile=fixture_profile(); grid=build_grid(b,'0',profile,.1)
    tools=NavigationTools(b,grid,RegionCompiler(b,profile,True),RegionPlanner(),grid.cell((-2,-2)))
    with pytest.raises(ValueError): tools.call('exec',{'code':'print(1)'})
    with pytest.raises(ValueError): tools.call('plan',{})
    result=tools.call('entity_query',{'text':'table'})
    assert result and 'source_objects' not in result[0] and 'vertices' not in result[0]
    assert tools.call('goal_region',{'expression':{'op':'near','anchors':['table']}})['status']=='valid'
    plan=tools.call('plan',{})
    assert plan['found'] and 'waypoints' not in plan and 'goal' not in plan


def test_unconfirmed_rate_blocks_before_any_request(tmp_path):
    ledger=BudgetLedger(tmp_path/'budget.db')
    client=GPTClient(tmp_path/'cache',ledger,{'model':'gpt-5-2025-08-07'})
    with pytest.raises(BudgetExhausted): client.request([{'role':'user','content':'test'}],{})
    assert ledger.summary()['calls']==[]


def test_rule_parser_does_not_ignore_requested_floor():
    from mesh_semantic_nav.language import RuleParser
    assert RuleParser().parse('去二楼茶桌附近',room()).status=='entity_not_found'


@pytest.mark.parametrize('expression',[{'op':'execute_python','anchors':['table']},
    {'op':'between','anchors':['table','table']},{'op':'near','anchors':['missing']},
    {'op':'near','anchors':['table'],'distance':-1},{'op':'front','anchors':['cabinet'],'frame':'object'}])
def test_malformed_or_unresolved_goals_never_become_valid(expression):
    assert checked_intent({'status':'resolved','expression':expression},room()).status!='resolved'


def test_prediction_derived_annotation_rejected(tmp_path):
    b=room(); data={'map_hash':b.fingerprint,'annotator':'test','reviewed_at':'2026-11-12','features':[
        {'properties':{'id':'x','floor':'0','provenance':'algorithm_prediction'},'geometry':{'type':'Polygon','coordinates':[[[0,0],[1,0],[1,1],[0,0]]]}}]}
    p=tmp_path/'input.json'; p.write_text(json.dumps(data),encoding='utf8')
    with pytest.raises(ValueError): import_annotations(p,b,tmp_path/'gold.json')
