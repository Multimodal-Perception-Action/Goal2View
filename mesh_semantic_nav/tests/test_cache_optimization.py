import copy
import numpy as np
import pytest
from shapely.geometry import Polygon, LineString, GeometryCollection
from mesh_semantic_nav.query_cache_optimized import FramedQueryCache, OptimizedComparisonCompiler
from mesh_semantic_nav.query_cache import ComparisonCompiler
from mesh_semantic_nav.fixtures import room, fixture_profile
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.types import GoalIntent
from mesh_semantic_nav.cache_profiling import StageProfiler


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('packing', [False, True])
def test_exact_bytes_and_eviction_randomized(reverse, packing):
    rng = np.random.default_rng(1021)
    fast = FramedQueryCache(1300, reverse, packing, True)
    slow = FramedQueryCache(1300, reverse, packing, False)
    for i in range(160):
        key = ('semantic', str(rng.integers(15)))
        if i % 7 == 0:
            ids = [str(rng.integers(5))]
            assert fast.invalidate(ids) == slow.invalidate(ids)
        elif i % 3 == 0:
            a, b = fast.get(key), slow.get(key)
            assert (a is None and b is None) or np.array_equal(a, b)
        else:
            mask = rng.random((13, 27)) > .5
            ids = [str(rng.integers(5)), str(rng.integers(5))]
            for store in (fast, slow): store.put(key, mask, ids)
        assert fast.bytes() == len(fast.serialize()) <= fast.budget
        assert fast.serialize() == slow.serialize()
        assert list(fast.entries) == list(slow.entries)
        assert fast.reverse == slow.reverse
    assert fast.evictions > 0
    fast.put('too-big', rng.random((500, 500)), ['large'])
    assert fast.bytes() == len(fast.serialize()) <= fast.budget
    assert fast.get('too-big') is None
    with pytest.raises(ValueError): FramedQueryCache(1)


def test_lossless_geometry_holes_lines_and_masks_no_aliasing():
    store = FramedQueryCache(100000, True)
    shape = GeometryCollection([Polygon([(0,0),(4,0),(4,4),(0,4)],
                               [[(1,1),(1,3),(3,3),(3,1)]]), LineString([(5,0),(5,3)])])
    store.put('g', shape, ['a'])
    assert store.get('g').wkb == shape.wkb
    mask = np.array([[True, False, True], [False, True, False]])
    store.put('mask', mask, ['a'])
    mask[:] = False
    got = store.get('mask')
    assert got.sum() == 3
    got[:] = False
    assert store.get('mask').sum() == 3
    assert not any(isinstance(v, np.ndarray) for e in store.entries.values() for v in e.values())


@pytest.mark.parametrize('method', ['whole', 'memo', 'dependency'])
@pytest.mark.parametrize('optimization', ['all', 'accounting', 'packing'])
def test_optimized_matches_frozen_after_related_unrelated_and_connectivity_updates(method, optimization):
    b = room(); robot = fixture_profile(); grid = build_grid(b, '0', robot, .12)
    old = ComparisonCompiler(b, robot, method, 12000)
    new = OptimizedComparisonCompiler(b, robot, method, 12000, optimization)
    queries = [ {'op':'near','anchors':['table']},
                {'op':'left','anchors':['chair'],'frame':'world'},
                {'op':'between','anchors':['table','chair']},
                {'op':'and','children':[{'op':'near','anchors':['table']},
                                        {'op':'near','anchors':['chair'],'distance':2.}]} ]
    for revision in range(4):
        if revision:
            change = np.eye(4); change[0,3] = .1
            b.revise_entity('chair', transform=change)
            old.invalidate(['chair']); new.invalidate(['chair'])
            grid.dynamic_blocked[revision,:] = True
        for expr in queries * 2:
            intent = GoalIntent('resolved', copy.deepcopy(expr))
            a = old.compile(intent, grid, grid.cell((-2,-2)))
            c = new.compile(intent, grid, grid.cell((-2,-2)))
            for k in ['semantic','standable','reachable']:
                assert np.array_equal(getattr(a,k),getattr(c,k))
            assert new.store.bytes() == len(new.store.serialize()) <= new.store.budget
    robot.margin += .01
    a = old.compile(intent, grid, grid.cell((-2,-2)))
    c = new.compile(intent, grid, grid.cell((-2,-2)))
    assert np.array_equal(a.semantic,c.semantic)


def test_profiler_exclusive_sum_equals_outer_duration():
    p = StageProfiler(); p.active = True
    with p.span('outer'):
        with p.span('inner'): sum(range(50))
    result = p.snapshot()
    assert sum(v['exclusive_ms'] for v in result.values()) == pytest.approx(result['outer']['inclusive_ms'])
