"""Scripted provider failure/control tests, not evidence of real API success."""
import copy
import json
import pytest
from mesh_semantic_nav.fixtures import room,fixture_profile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.semantic_tools import SemanticNavigationTools
from mesh_semantic_nav.semantic_agent import BoundedSemanticAgent
from mesh_semantic_nav.language import BudgetExhausted


def toolset():
    b=room();p=fixture_profile();g=build_grid(b,'0',p,.2)
    return SemanticNavigationTools(b,g,RegionCompiler(b,p,True),RegionPlanner(),g.cell((-2,-2)))


def tool(name,args,ident):
    return {'role':'assistant','tool_calls':[{'id':ident,'type':'function',
            'function':{'name':name,'arguments':json.dumps(args)}}]}


def answer(expr=None,status='resolved'):
    payload={'status':status}
    if expr is not None:payload['expression']=expr
    return {'role':'assistant','content':json.dumps(payload)}


class ScriptedProvider:
    def __init__(self,messages):self.messages=messages;self.requests=[]
    def request(self,messages,context,**kwargs):
        self.requests.append((copy.deepcopy(messages),copy.deepcopy(context),kwargs))
        return {'choices':[{'message':self.messages[len(self.requests)-1]}]},False


def test_agent_can_choose_tool_order_without_forcing_plan_second_round():
    selection={'select':'nearest','candidates':['table','cabinet'],'reference':'chair'}
    expr={'op':'near','anchors':[selection]}
    client=ScriptedProvider([tool('entity_query',{'text':'table|cabinet'},'1'),
        tool('rank_entities',selection,'2'),tool('goal_region',{'expression':expr},'3'),
        tool('reachable',{},'4'),tool('plan',{},'5'),answer(expr)])
    result=BoundedSemanticAgent(client).run('到离椅子更近的桌子或柜子附近',toolset(),{'kind':'world','yaw':0.},{'repeat_id':2})
    assert result['status']=='resolved' and result['rounds']==6 and result['calls']==5
    assert result['intent']['expression']['anchors']==['table']
    assert all(r[2]['tool_choice']=='auto' for r in client.requests)
    assert client.requests[0][1]['experiment_context']=={'repeat_id':2}
    tool_messages=[m for m in client.requests[-1][0] if m['role']=='tool']
    assert all('distance_m' not in m['content'] and 'selector_evidence' not in m['content'] for m in tool_messages)


def test_direct_answer_without_region_and_plan_is_not_success():
    c=ScriptedProvider([answer({'op':'near','anchors':['table']})])
    result=BoundedSemanticAgent(c).run('桌子附近',toolset(),{'kind':'world','yaw':0.})
    assert result['status']=='grounding_not_verified'


def test_unreachable_region_does_not_authorize_substituting_another_target():
    t=toolset()
    original={'op':'near','anchors':['table']}
    changed={'op':'near','anchors':['chair']}
    c=ScriptedProvider([tool('goal_region',{'expression':original},'1'),
                       tool('goal_region',{'expression':changed},'2'),
                       tool('plan',{},'3'),answer(changed)])
    result=BoundedSemanticAgent(c).run('桌子附近',t,{'kind':'world','yaw':0.})
    assert result['history'][1]['result']['error']=='meaning_change_rejected'
    assert result['status']=='grounding_not_verified'
    assert t.last_expression==original


def test_typed_clarification_and_invalid_arguments_do_not_leak_details():
    expression={'op':'front','anchors':['cabinet'],'frame':'object'}
    c=ScriptedProvider([tool('goal_region',{'expression':expression},'1'),
                       answer(status='needs_clarification')])
    result=BoundedSemanticAgent(c).run('柜子正前方',toolset(),{'kind':'world','yaw':0.})
    assert result['status']=='needs_clarification'
    outgoing=c.requests[-1][0][-1]
    assert json.loads(outgoing['content'])=={'status':'needs_clarification'}


def test_round_limit_and_twelve_call_limit_are_enforced():
    messages=[{'role':'assistant','tool_calls':[
        {'id':f'{r}-{i}','function':{'name':'not_allowed','arguments':'{}'}} for i in range(5)]} for r in range(6)]
    c=ScriptedProvider(messages)
    result=BoundedSemanticAgent(c).run('桌子附近',toolset(),{'kind':'world','yaw':0.})
    assert result['status']=='tool_limit' and result['calls']==12 and len(result['history'])==12
    assert len(c.requests)==3
    c=ScriptedProvider([tool('relation_query',{},str(i)) for i in range(6)])
    result=BoundedSemanticAgent(c).run('桌子附近',toolset(),{'kind':'world','yaw':0.})
    assert result['status']=='round_limit' and result['rounds']==6


def test_budget_and_provider_errors_have_explicit_exit_status():
    class NoBudget:
        def request(self,*args,**kwargs):raise BudgetExhausted('test')
    failed=BoundedSemanticAgent(NoBudget()).run('x',toolset(),{'kind':'world'})
    assert failed['status']=='budget_exhausted' and failed['intent'] is None
    class BadResponse:
        def request(self,*args,**kwargs):return {'choices':[]},False
    assert BoundedSemanticAgent(BadResponse()).run('x',toolset(),{'kind':'world'})['status']=='parse_error'
    with pytest.raises(ValueError):BoundedSemanticAgent(NoBudget(),max_calls=13)
    with pytest.raises(ValueError):BoundedSemanticAgent(NoBudget(),max_rounds=7)


def test_report_unresolved_returns_a_structured_negative_intent():
    c=ScriptedProvider([tool('report_unresolved',{'status':'entity_not_found','explanation':'Absent target'},'1')])
    result=BoundedSemanticAgent(c).run('missing target',toolset(),{'kind':'world','yaw':0.})
    assert result['status']==result['intent']['status']=='entity_not_found'
    assert result['intent']['expression'] is None


def test_resolved_language_can_have_unreachable_navigation_status():
    tools=toolset();tools.grid.dynamic_blocked[:]=True
    expr={'op':'near','anchors':['table']}
    c=ScriptedProvider([tool('goal_region',{'expression':expr},'1'),tool('plan',{},'2'),answer(expr)])
    result=BoundedSemanticAgent(c).run('桌子附近',tools,{'kind':'world','yaw':0.})
    assert result['status']=='unreachable' and result['intent']['status']=='resolved'


def test_start_view_frame_must_match_tools_and_final_answer():
    expr={'op':'left','anchors':['table'],'frame':'start_view','yaw':1.0}
    c=ScriptedProvider([tool('goal_region',{'expression':expr},'1'),answer(expr)])
    result=BoundedSemanticAgent(c).run('桌子左边',toolset(),{'kind':'start_view','yaw':0.,'pose':[1,2,0]})
    assert result['status']=='parse_error'
    assert result['history'][0]['result']['error']=='invalid_frozen_reference_frame'
    sent=c.requests[0][0][-1]['content']
    assert '"pose"' not in sent
