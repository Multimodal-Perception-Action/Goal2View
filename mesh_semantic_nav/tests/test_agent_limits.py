"""Failure-path unit tests only; never counted as real API acceptance."""
import json
from mesh_semantic_nav.agent import BoundedAgent,NavigationTools
from mesh_semantic_nav.fixtures import room,fixture_profile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.planning import RegionPlanner


def toolset():
    bundle=room(); profile=fixture_profile(); grid=build_grid(bundle,'0',profile,.2)
    return NavigationTools(bundle,grid,RegionCompiler(bundle,profile,True),RegionPlanner(),grid.cell((-2,-2)))


def test_agent_tool_failures_never_exceed_eight_calls():
    class FailureFixture:
        requests=0
        def request(self,*args,**kwargs):
            self.requests+=1
            return {'choices':[{'message':{'role':'assistant','tool_calls':[
                {'id':str(i),'type':'function','function':{'name':'exec','arguments':'{}'}} for i in range(4)]}}]},False
    fixture=FailureFixture(); result=BoundedAgent(fixture).run('桌子附近',toolset(),{'kind':'world','yaw':0.})
    assert result['status']=='tool_limit' and len(result['history'])==8 and fixture.requests<=3
    assert all('error' in h['result'] for h in result['history'])


def test_unverified_model_answer_is_not_agent_success():
    class InvalidFixture:
        def request(self,*args,**kwargs):
            content={'status':'resolved','expression':{'op':'near','anchors':['table']}}
            return {'choices':[{'message':{'role':'assistant','content':json.dumps(content)}}]},False
    result=BoundedAgent(InvalidFixture()).run('桌子附近',toolset(),{'kind':'world','yaw':0.})
    assert result['status']=='grounding_not_verified'


def test_malformed_provider_payload_does_not_execute_tools():
    class BrokenFixture:
        def request(self,*args,**kwargs):return {'choices':[]},False
    result=BoundedAgent(BrokenFixture()).run('桌子附近',toolset(),{'kind':'world','yaw':0.})
    assert result['status']=='parse_error' and result['calls']==0


def test_tools_ground_cross_floor_goal_with_real_portal_graph():
    import numpy as np
    from mesh_semantic_nav.types import Grid,Floor,Connection
    bundle=room();bundle.entity('table').floor='1';bundle.floors=[Floor('0',0,[]),Floor('1',2,[])]
    profile=fixture_profile();profile.capabilities={'elevator':{'verified':True,'rise_m':2.}}
    bundle.connections=[Connection('lift','elevator','0','1',[-2,-2,0],[-2,-2,2],{'rise_m':2.},verified=True)]
    grids={f:Grid((-4,-3),.1,np.ones((60,80),bool),np.zeros((60,80),bool),f,float(f)*2) for f in ['0','1']}
    compilers={f:RegionCompiler(bundle,profile,True) for f in grids}
    tools=NavigationTools(bundle,grids['0'],compilers['0'],RegionPlanner(),grids['0'].cell((-3,-2)),grids,compilers)
    goal=tools.call('goal_region',{'expression':{'op':'near','anchors':['table'],'floor':'1'}})
    assert goal['status']=='valid' and tools.call('reachable',{})['reachable']
    plan=tools.call('plan',{});assert plan['found'] and plan['connections']==[('lift',True)]
    bundle.connections[0].verified=False
    assert not tools.call('plan',{})['found']
