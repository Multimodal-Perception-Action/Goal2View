"""Local geometric/validation tests; no API responses or physical acceptance."""
import copy
import json
import numpy as np
import pytest
from mesh_semantic_nav.fixtures import MeshBuilder, room, fixture_profile
from mesh_semantic_nav.types import Floor
from mesh_semantic_nav.geometry import GeometryStore, build_grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.planning import RegionPlanner
from mesh_semantic_nav.semantic_tools import (SemanticResolutionError, rank_selector, resolve_expression,
    checked_semantic_intent, SemanticNavigationTools, public_semantic_tool_result)


def ranking_fixture():
    builder = MeshBuilder()
    builder.box('reference',[0,0,.2],[.2,.2,.4])
    builder.box('near_in_name',[2,0,.2],[.2,.2,.4],label='nearest chair')
    builder.box('far_in_name',[4,0,.2],[7.,.2,.4],label='farthest chair')
    return builder.bundle([Floor('0',0,[])])


def selector(mode='nearest', candidates=None, reference='reference'):
    return {'select':mode,'candidates':candidates or ['near_in_name','far_in_name'],'reference':reference}


def navigation_tools(bundle=None):
    bundle = room() if bundle is None else bundle
    profile = fixture_profile();grid = build_grid(bundle,'0',profile,.2)
    return SemanticNavigationTools(bundle,grid,RegionCompiler(bundle,profile,True),
                                   RegionPlanner(),grid.cell((-2,-2)))


def test_footprint_distance_not_centroid_name_or_candidate_order():
    bundle=ranking_fixture()
    near=rank_selector(selector(),bundle)
    assert near['selected_id']=='far_in_name'
    assert near['ranking'][0]['distance_m']==pytest.approx(.4)
    assert rank_selector(selector('farthest'),bundle)['selected_id']=='near_in_name'
    assert rank_selector(selector(candidates=['far_in_name','near_in_name']),bundle)['selected_id']=='far_in_name'


def test_concave_mesh_not_bbox_selects_the_correct_candidate():
    b=MeshBuilder()
    # L footprint: the reference lies inside the bbox but outside the Mesh.
    b.add('concave',[[0,0,0],[4,0,0],[4,1,0],[1,1,0],[1,4,0],[0,4,0]],
          [[0,1,2],[0,2,3],[0,3,4],[0,4,5]])
    b.box('reference',[2,2,.2],[.2,.2,.4])
    b.box('compact',[2.5,2.5,.2],[.2,.2,.4])
    bundle=b.bundle([Floor('0',0,[])])
    result=rank_selector(selector(candidates=['concave','compact']),bundle)
    assert result['selected_id']=='compact'
    assert result['ranking'][0]['distance_m']==pytest.approx(np.sqrt(.18))


@pytest.mark.parametrize('gap',[0.,.019,.02])
@pytest.mark.parametrize('mode',['nearest','farthest'])
def test_two_centimetre_ties_are_never_broken_by_id(gap,mode):
    b=MeshBuilder()
    b.box('reference',[0,0,.2],[.2,.2,.4])
    b.box('a',[1,0,.2],[.2,.2,.4])
    b.box('z',[-1-gap,0,.2],[.2,.2,.4])
    bundle=b.bundle([Floor('0',0,[])])
    with pytest.raises(SemanticResolutionError) as error:
        rank_selector(selector(mode,['z','a']),bundle)
    assert error.value.status=='needs_clarification'
    assert error.value.code=='geometric_tie'
    assert set(error.value.details['tied_ids'])=={'a','z'}


def test_selector_geometry_version_changes_and_no_input_mutation():
    bundle=ranking_fixture();geometry=GeometryStore(bundle)
    expr={'op':'and','children':[
        {'op':'near','anchors':[selector()]},
        {'op':'near','anchors':['reference'],'distance':2.}]}
    original=copy.deepcopy(expr)
    canonical=resolve_expression(expr,bundle,geometry)
    assert canonical['children'][0]['anchors']==['far_in_name']
    assert expr==original
    transform=np.eye(4);transform[0,3]=20
    bundle.revise_entity('far_in_name',transform=transform)
    assert resolve_expression(expr,bundle,geometry)['children'][0]['anchors']==['near_in_name']


@pytest.mark.parametrize('invalid,expected',[
    ({'select':'nearest','candidates':[],'reference':'reference'},'parse_error'),
    ({'select':'nearest','candidates':['missing'],'reference':'reference'},'entity_not_found'),
    ({'select':'nearest','candidates':['near_in_name'],'reference':'missing'},'entity_not_found'),
    ({'select':'nearest','candidates':['near_in_name','near_in_name'],'reference':'reference'},'parse_error'),
    ({'select':'random','candidates':['near_in_name'],'reference':'reference'},'parse_error'),
    ({'select':{},'candidates':['near_in_name'],'reference':'reference'},'parse_error'),
    ({'select':'nearest','candidates':['near_in_name'],'reference':'reference','distance':0},'parse_error')])
def test_invalid_or_missing_references_have_explicit_status(invalid,expected):
    with pytest.raises(SemanticResolutionError) as error:rank_selector(invalid,ranking_fixture())
    assert error.value.status==expected


def test_cross_floor_selection_not_projected_to_same_xy():
    b=ranking_fixture();b.entity('far_in_name').floor='1';b.floors.append(Floor('1',3,[]))
    with pytest.raises(SemanticResolutionError) as error:rank_selector(selector(),b)
    assert error.value.status=='parse_error' and error.value.code=='cross_floor_selector'


def test_unresolved_object_frame_and_payload_errors_are_preserved():
    b=room()
    intent=checked_semantic_intent({'status':'resolved','expression':{'op':'front','anchors':['cabinet'],'frame':'object'}},b)
    assert intent.status=='needs_clarification'
    assert checked_semantic_intent([],b).status=='parse_error'
    assert checked_semantic_intent({'status':'resolved','expression':{'op':'near','anchors':['missing']}},b).status=='entity_not_found'


def test_end_near_ambiguity_matches_the_independent_spatial_protocol():
    b=MeshBuilder()
    b.box('table',[0,0,.5],[4.,1.,1.])
    b.box('reference',[0,3,.5],[.5,.5,1.])
    bundle=b.bundle([Floor('0',0,[])])
    expression={'op':'end_near','anchors':['table','reference']}
    intent=checked_semantic_intent({'status':'resolved','expression':expression},bundle)
    assert intent.status=='needs_clarification' and intent.explanation=='ambiguous_reference_end'
    change=np.eye(4);change[0,3]=2.
    bundle.revise_entity('reference',transform=change)
    assert resolve_expression(expression,bundle)==expression


def test_tool_resolution_and_single_call_resolver_share_the_same_geometry():
    tools=navigation_tools()
    expression={'op':'near','anchors':[{'select':'nearest','candidates':['table','cabinet'],'reference':'chair'}]}
    expected=resolve_expression(expression,tools.bundle,tools.compiler.geometry)
    result=tools.call('goal_region',{'expression':expression})
    assert tools.last_expression==expected and result['selector_evidence']
    assert tools.call('plan',{})['found']
    assert tools.verified_current_plan()


def test_goal_cannot_change_to_make_route_feasible_and_old_plans_expire():
    tools=navigation_tools()
    original={'op':'near','anchors':['table']}
    tools.call('goal_region',{'expression':original})
    tools.call('plan',{})
    with pytest.raises(SemanticResolutionError) as error:
        tools.call('goal_region',{'expression':{'op':'near','anchors':['chair']}})
    assert error.value.code=='meaning_change_rejected'
    tools.grid.dynamic_blocked[4,4]=True
    assert not tools.verified_current_plan()
    with pytest.raises(SemanticResolutionError) as error:tools.call('plan',{})
    assert error.value.code=='map_changed_recompute_goal'
    tools.call('goal_region',{'expression':original});tools.call('plan',{})
    assert tools.verified_current_plan()


def test_private_geometry_evidence_is_stripped_from_outbound_messages():
    raw={'status':'resolved','selected_id':'x','ranking':[{'entity_id':'x','distance_m':123.456}],
         'catalog':[{'id':'x','label':'椅子','aliases':[],'floor':'0','yaw':None,
                     'coordinates':[99,88],'mesh':'private_mesh'}],
         'path':'/private/path','map_hash':'secret_hash','start':[1,2]}
    public=public_semantic_tool_result('rank_entities',raw)
    assert public=={'status':'resolved','selected_id':'x','catalog':[
        {'id':'x','label':'椅子','aliases':[],'floor':'0','yaw':None}]}
    assert public_semantic_tool_result('goal_region',{'status':'needs_clarification','error':'geometric_tie','details':raw})=={'status':'needs_clarification'}
    assert public_semantic_tool_result('plan',{'found':True,'planning_ms':10,'path':[1,2]})=={'found':True}
