from pathlib import Path
from dataclasses import asdict
import importlib.util
import json
import re
import numpy as np
import pytest
from shapely.geometry import Point
from mesh_semantic_nav.fixtures import room, fixture_profile, MeshBuilder
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.types import Floor
from mesh_semantic_nav.scoring_geometry import AnalyticAnnotationScorer


path=Path(__file__).resolve().parents[1]/'scripts/prepare_semantic_pilot.py'
spec=importlib.util.spec_from_file_location('semantic_pilot_data',path)
pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)


def scene_spec(scene_id='fixture1'):
    return {'id':scene_id,'split':'development','bundle':'map','robot_profile':'robot.json',
            'floor':'0','start_xyyaw':[-2.,-2.,.4],
            'audit_status':'source_geometry_and_catalog_reviewed',
            'roles':{'primary':'table','secondary':'chair','reference':'cabinet',
                     'candidates':['chair','table'],'candidate_label':'候选物体'},
            'missing_object_label':'不存在的自行车','missing_reference_label':'不存在的冰箱'}


def test_fixed_balanced_intents_without_result_selection():
    bundle=room();config=scene_spec();items=pilot.fixed_intents(config,bundle)
    assert len(items)==20
    assert pilot.Counter(x['group'] for x in items)==pilot.Counter(pilot.GROUP_COUNTS)
    assert len({x['id'] for x in items})==20
    assert all(len(set(x['paraphrases']))==3 for x in items)
    assert sum(x['declared_status']=='needs_clarification' for x in items)==2
    assert sum(x['declared_status']=='entity_not_found' for x in items)==2
    # Template selection is unchanged when source geometry moves.
    transform=np.eye(4);transform[0,3]=8.
    bundle.revise_entity('chair',transform=transform)
    assert items==pilot.fixed_intents(config,bundle)


def test_selector_paraphrases_explicitly_scope_candidates_without_answer_leak():
    bundle=room();config=scene_spec();items=pilot.fixed_intents(config,bundle)
    for item in items:
        expr=item['expression']
        if expr and any(isinstance(a,dict) for a in expr.get('anchors',[])):
            for text in item['paraphrases']:
                assert all(bundle.entity(e).label in text for e in config['roles']['candidates'])
    bundle.entity('table').label=bundle.entity('chair').label='同名候选'
    items=pilot.fixed_intents(config,bundle)
    selected=next(i for i in items if i['group']=='multi_compound')
    assert all('目录ID：chair' in t and '目录ID：table' in t for t in selected['paraphrases'])


def test_numeric_suffix_labels_never_merge_with_distance_digits():
    bundle=room();config=scene_spec()
    before=pilot.fixed_intents(config,bundle)
    labels={'table':'餐桌L1','chair':'餐椅L2','cabinet':'展示柜R3'}
    for eid,name in labels.items():bundle.entity(eid).label=name
    after=pilot.fixed_intents(config,bundle)
    assert [i['expression'] for i in after]==[i['expression'] for i in before]
    assert [i['declared_status'] for i in after]==[i['declared_status'] for i in before]
    for item in after:
        for text in item['paraphrases']:
            for label in labels.values():
                assert re.search(re.escape(label)+r'[0-9]',text) is None,text
    grounded=next(i for i in after if i['group']=='grounded')
    assert '餐桌L1周围 0.25 米' in grounded['paraphrases'][0]


def test_independent_selector_ties_and_missing_are_retained():
    b=MeshBuilder()
    b.box('floor',[0,0,-.05],[10,10,.1])
    b.box('reference',[0,0,.5],[1,1,1])
    b.box('a',[-2,0,.5],[1,1,1])
    b.box('b',[2,0,.5],[1,1,1])
    bundle=b.bundle([Floor('0',0,['floor'])]);scorer=AnalyticAnnotationScorer(bundle)
    expression={'op':'near','anchors':[{'select':'nearest','candidates':['a','b'],'reference':'reference'}]}
    value,status,trace=pilot.independent_resolve(expression,bundle,scorer)
    assert value is None and status=='needs_clarification' and trace[-1]['error']=='selector_distance_tie'
    transform=np.eye(4);transform[0,3]=.05;bundle.revise_entity('b',transform=transform)
    value,status,trace=pilot.independent_resolve(expression,bundle,AnalyticAnnotationScorer(bundle))
    assert status=='resolved' and value['anchors']==['a']
    expression['anchors'][0]['reference']='not_there'
    assert pilot.independent_resolve(expression,bundle,scorer)[1]=='entity_not_found'


def test_selector_two_centimetre_float_boundary_is_not_arbitrarily_resolved():
    bundle=room();scorer=AnalyticAnnotationScorer(bundle)
    class DistanceOnly:
        def __init__(self,eid):self.eid=eid
        def distance(self,other):return {'table':1.,'chair':1.02}[self.eid]
    scorer.projection=lambda eid:DistanceOnly(eid)
    expression={'op':'near','anchors':[{'select':'nearest','candidates':['table','chair'],'reference':'cabinet'}]}
    assert 1.02-1.>.02
    assert pilot.independent_resolve(expression,bundle,scorer)[1]=='needs_clarification'


@pytest.mark.parametrize('expression',[
    {'op':'near','anchors':['table'],'distance':.7},
    {'op':'front','anchors':['table'],'frame':'world','distance':1.1},
    {'op':'left','anchors':['chair'],'frame':'object','distance':.6},
    {'op':'right','anchors':['table'],'frame':'start_view','yaw':.4,'distance':1.},
    {'op':'between','anchors':['table','chair'],'width':.5},
    {'op':'end_near','anchors':['table','cabinet'],'distance':.75,'width':.3},
    {'op':'and','children':[{'op':'near','anchors':['table'],'distance':2.},
                            {'op':'near','anchors':['chair'],'distance':2.}]},
])
def test_vector_oracle_agrees_with_independent_scalar_protocol(expression):
    bundle=room();scorer=AnalyticAnnotationScorer(bundle)
    grid=build_grid(bundle,'0',fixture_profile(),.25)
    actual=pilot.analytic_mask(expression,grid,scorer)
    x,y=grid.centers()
    expected=np.asarray([[scorer.relation_contains(expression,Point(x[r,c],y[r,c]))
                          for c in range(x.shape[1])] for r in range(x.shape[0])])
    assert np.array_equal(actual,expected)


def test_prepare_retains_empty_regions_and_freezes_smoke(tmp_path,monkeypatch):
    # A poisoned compiler ensures generation never uses the tested algorithm.
    import mesh_semantic_nav.regions as regions
    monkeypatch.setattr(regions.RegionCompiler,'compile',lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('compiler used as labels')))
    bundle=room();bundle.save(tmp_path/'map')
    (tmp_path/'robot.json').write_text(json.dumps(asdict(fixture_profile())))
    config={'schema':1,'scenes':[scene_spec()]}
    source=tmp_path/'roles.json';source.write_text(json.dumps(config,ensure_ascii=False),encoding='utf-8')
    output=tmp_path/'pilot';data=pilot.prepare(source,output,.25,preview=False)
    assert data['counts']=={'scenes':1,'independent_intents':20,'utterances':60}
    assert len(data['tasks'])==60 and len({t['id'] for t in data['tasks']})==60
    smoke=json.loads((output/'smoke.json').read_text(encoding='utf-8'))
    assert len(smoke['tasks'])==4
    assert [t['group'] for t in smoke['tasks']]==list(pilot.GROUP_COUNTS)
    assert all(t['variant']==0 for t in smoke['tasks'])
    assert data['protocol']['review_status']=='human_review_pending'
    assert data['generation_api_calls']==0
    assert (output/'fixture1/review.geojson').is_file()
    with np.load(output/'fixture1/oracle_masks.npz') as labels:
        assert len(labels.files)==60
    # Empty/unreachable cases remain tasks, not success-filtered samples.
    assert any(i['expected_region_status']!='valid' for i in data['intents'])
    with pytest.raises(FileExistsError):pilot.prepare(source,output,.25,preview=False)


def test_missing_label_and_unaudited_roles_are_rejected():
    bundle=room();spec=scene_spec();spec['missing_object_label']='桌子'
    with pytest.raises(ValueError):pilot.fixed_intents(spec,bundle)
    spec=scene_spec();spec['audit_status']='not_checked'
    with pytest.raises(ValueError):pilot.fixed_intents(spec,bundle)
    spec=scene_spec();spec['id']='../escape'
    with pytest.raises(ValueError):pilot.fixed_intents(spec,bundle)


def test_reachable_oracle_has_no_diagonal_corner_cutting():
    free=np.array([[True,False],[False,True]])
    assert pilot.reachable_component(free,(0,0)).sum()==1
    assert not pilot.reachable_component(free,(-1,0)).any()
