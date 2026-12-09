import copy
import numpy as np
import pytest
from mesh_semantic_nav.fixtures import room,fixture_profile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.regions import RegionCompiler
from mesh_semantic_nav.types import GoalIntent
from mesh_semantic_nav.evaluation import score_physical_endpoint,summarize_runs


def test_whole_region_cache_is_strong_and_does_not_cache_reachability():
    b=room();p=fixture_profile();g=build_grid(b,'0',p,.1);start=g.cell((-2,-2))
    ordinary=RegionCompiler(b,p,cache_policy='region');indexed=RegionCompiler(b,p,cache_policy='primitive')
    intent=GoalIntent('resolved',{'op':'near','anchors':['table']})
    for _ in range(3):
        a,c=ordinary.compile(intent,g,start),indexed.compile(intent,g,start)
        assert np.array_equal(a.semantic,c.semantic) and np.array_equal(a.reachable,c.reachable)
    assert ordinary.hits==indexed.hits==2 and ordinary.misses==indexed.misses==1
    g.dynamic_blocked[:]=True;g.version+=1
    for method in [ordinary,indexed]:
        changed=method.compile(intent,g,start)
        assert changed.semantic.any() and not changed.standable.any() and not changed.reachable.any()
        assert method.misses==1  # occupancy alone cannot stale semantic geometry


def test_region_cache_versions_and_invalidation_match_index():
    b=room();p=fixture_profile();g=build_grid(b,'0',p,.1);start=g.cell((-2,-2))
    c=RegionCompiler(b,p,cache_policy='region');intent=GoalIntent('resolved',{'op':'near','anchors':['chair']})
    before=c.compile(intent,g,start).semantic.copy()
    transform=np.eye(4);transform[0,3]=1
    b.revise_entity('table',transform=transform);c.invalidate(['table'])
    c.compile(intent,g,start);assert c.hits==1
    b.revise_entity('chair',transform=transform);c.invalidate(['chair'])
    changed=c.compile(intent,g,start)
    expected=RegionCompiler(b,p).compile(intent,g,start)
    assert not np.array_equal(before,changed.semantic)
    assert np.array_equal(expected.semantic,changed.semantic)
    old=c.misses;p.margin+=.01;c.compile(intent,g,start);assert c.misses>old


def test_only_index_reuses_subexpressions_across_different_queries():
    b=room();p=fixture_profile();g=build_grid(b,'0',p,.1);start=g.cell((-2,-2))
    a=RegionCompiler(b,p,cache_policy='region');c=RegionCompiler(b,p,cache_policy='primitive')
    child={'op':'near','anchors':['table']}
    for method in [a,c]:method.compile(GoalIntent('resolved',child),g,start)
    intent=GoalIntent('resolved',{'op':'and','children':[child,{'op':'near','anchors':['chair']}]})
    assert np.array_equal(a.compile(intent,g,start).semantic,c.compile(intent,g,start).semantic)
    assert c.hits>a.hits and c.misses<a.misses
    before=a.misses;a.compile(intent,g,start);assert a.misses==before and a.hits==1


@pytest.mark.parametrize('status',['timeout','no_progress','runtime_error'])
def test_ended_inside_without_completion_is_failure(status):
    score=score_physical_endpoint({'status':status,'arrived':False},[{'xyz':[0,0,.1]}],[0,0])
    assert not score['physical_success'] and score['endpoint_distance_m']==0


def test_pending_annotation_never_counts_as_gold():
    annotation={'provenance':'human_annotation','review_status':'pending'}
    with pytest.raises(ValueError):score_physical_endpoint({'status':'arrived','arrived':True},[{'xyz':[0,0,.1]}],annotation=annotation)


def test_unscored_semantic_tasks_not_counted_as_failures_and_paths_consistent():
    row={'task_class':'static_language','status':'arrived','arrived':True,'feasibility_verified':True,
         'endpoint_score':{'physical_success':None},'physical_metrics':{'actual_path_m':2.5}}
    summary=summarize_runs([row])['static_language']
    assert summary['success_rate'] is None and summary['scored_eligible']==0
    assert summary['predicted_region_completions']==1 and summary['median_path_m']==2.5


def test_assistant_review_is_explicit_and_never_relabelled_human():
    annotation={'id':'example','provenance':'assistant_reviewed_geometry','review_status':'approved',
        'reviewer':'AI','reviewed_at':'2026-11-12','base_z':0.,
        'geometry':{'type':'Polygon','coordinates':[[[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]]]}}
    score=score_physical_endpoint({'status':'arrived','arrived':True},[{'xyz':[0,0,.1]}],annotation=annotation)
    assert score['physical_success'] and score['annotation_provenance']=='assistant_reviewed_geometry'
    assert score['score_status']=='assistant_reviewed_geometry_only'
