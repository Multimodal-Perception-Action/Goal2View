"""Fixed-input CPU worker, optionally profiled; never starts physics or APIs."""
from pathlib import Path
import argparse, json, time, resource, os, platform
import numpy as np
import psutil
from mesh_semantic_nav.bundle import MapBundle, file_hash
from mesh_semantic_nav.types import RobotProfile, GoalIntent, Grid
from mesh_semantic_nav.query_cache import ComparisonCompiler
from mesh_semantic_nav.cache_profiling import StageProfiler, difference

p = argparse.ArgumentParser()
for key in ['bundle', 'inputs', 'method', 'output']:
    p.add_argument('--' + key, required=True)
p.add_argument('--budget', type=int, required=True)
p.add_argument('--repeat', type=int, default=0)
p.add_argument('--implementation', choices=['baseline', 'optimized'], default='baseline')
p.add_argument('--optimization', choices=['all', 'accounting', 'packing'], default='all')
p.add_argument('--profile', action='store_true')
a = p.parse_args()
out = Path(a.output)
if out.exists(): raise FileExistsError(out)
inputs = Path(a.inputs)
manifest = json.loads((inputs / 'queries.json').read_text())
assert len(manifest['queries']) == 60
assert file_hash(inputs / 'queries.json') == (inputs / 'queries.sha256').read_text().strip()
prep = json.loads((inputs / 'preparation.json').read_text())
assert all(file_hash(inputs / name) == h for name, h in prep['grid_hashes'].items())
assert file_hash(inputs / 'reference.npz') == prep['reference_sha256']
b = MapBundle.load(a.bundle)
assert b.fingerprint == manifest['map_hash']
robot = RobotProfile(**manifest['robot'])
began = time.perf_counter()
if a.implementation == 'optimized':
    from mesh_semantic_nav.query_cache_optimized import OptimizedComparisonCompiler
    compiler = OptimizedComparisonCompiler(b, robot, a.method, a.budget, optimization=a.optimization)
else:
    compiler = ComparisonCompiler(b, robot, a.method, a.budget)
init_ms = (time.perf_counter() - began) * 1000
profiler = StageProfiler()
if a.profile: profiler.install(compiler)
reference = np.load(inputs / 'reference.npz')['masks']
rows = []
process = psutil.Process()
base_rss = process.memory_info().rss
start_wall = time.perf_counter()
state = -1
load_start = os.getloadavg()
for i, q in enumerate(manifest['queries']):
    update_ms = external_revision_ms = 0.
    before_profile = profiler.snapshot()
    if str(i) in manifest['events']:
        event = manifest['events'][str(i)]
        transform = np.eye(4)
        transform[:3, 3] = event['translation']
        began = time.perf_counter()
        b.revise_entity(event['entity'], transform=transform)
        external_revision_ms = (time.perf_counter() - began) * 1000
        profiler.active = a.profile
        began = time.perf_counter()
        with profiler.span('update_other'):
            compiler.invalidate([event['entity']])
        update_ms = (time.perf_counter() - began) * 1000
        profiler.active = False
    if state != q['grid_state']:
        state = q['grid_state']
        with np.load(inputs / f'grid-{state}.npz') as g:
            grid = Grid(tuple(g['origin']), float(g['resolution']), g['supported'],
                        g['static_blocked'], '0', float(g['z']), g['dynamic_blocked'], state)
    previous = compiler.statistics()
    profiler.active = a.profile
    began = time.perf_counter()
    with profiler.span('compile_other'):
        region = compiler.compile(GoalIntent('resolved', q['expression']), grid, grid.cell(q['start_xy']))
    query_ms = (time.perf_counter() - began) * 1000
    profiler.active = False
    actual = np.stack([region.semantic, region.standable, region.reachable])
    if not np.array_equal(actual, reference[i]):
        raise AssertionError(f'Mask mismatch {a.implementation} {a.method} {q["id"]}')
    stats = compiler.statistics()
    actual_bytes = len(compiler.store.serialize())
    assert stats['serialized_bytes'] == actual_bytes <= a.budget
    # This independent serialization audit and exact mask comparison are outside
    # timing. All serialization required by cache maintenance remains inside it.
    rows.append({'id': q['id'], 'group': q['group'], 'update_relation': q.get('update_relation'),
        'query_ms': query_ms, 'update_ms': update_ms, 'external_map_revision_ms': external_revision_ms,
        'exact_equal': True, 'semantic_cells': int(region.semantic.sum()),
        'reachable_cells': int(region.reachable.sum()),
        'geometry_evaluations_delta': stats['geometry_evaluations'] - previous['geometry_evaluations'],
        'expression_evaluations_delta': stats['expression_evaluations'] - previous['expression_evaluations'],
        'semantic_hits_delta': stats['semantic_cache_hits'] - previous['semantic_cache_hits'],
        'cache': stats, 'rss_bytes': process.memory_info().rss,
        'stages': difference(profiler.snapshot(), before_profile)})
data = {'implementation': a.implementation, 'optimization': a.optimization, 'profiled': a.profile,
    'method': a.method, 'budget': a.budget, 'repeat': a.repeat, 'rows': rows, 'all_equal': True,
    'init_ms': init_ms, 'query_total_ms': sum(x['query_ms'] for x in rows),
    'update_total_ms': sum(x['update_ms'] for x in rows),
    'external_map_revision_total_ms': sum(x['external_map_revision_ms'] for x in rows),
    'validation_inclusive_wall_s': time.perf_counter() - start_wall,
    'rss_baseline_bytes': base_rss,
    'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    'stages': profiler.snapshot(), 'inputs_sha256': file_hash(inputs / 'queries.json'),
    'reference_sha256': prep['reference_sha256'], 'host_load_start': load_start,
    'host_load_end': os.getloadavg(), 'host': platform.node(), 'python': platform.python_version(),
    'cpu_affinity': process.cpu_affinity(), 'api_calls': 0, 'physics_tasks': 0}
out.parent.mkdir(exist_ok=True, parents=True)
out.write_text(json.dumps(data, indent=2))
print(json.dumps({k: data[k] for k in ['implementation', 'method', 'budget', 'profiled',
                                     'query_total_ms', 'update_total_ms', 'all_equal']}), flush=True)
