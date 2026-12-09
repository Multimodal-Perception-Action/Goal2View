"""Frozen input adapter and independent scorer for 2026 transferred policies."""
import gzip, hashlib, importlib.util, json, math, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
E = Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
FRESH = ROOT.parent/'fresh-evaluation-20261201'
MANIFEST_HASH = '7f01eb7c30c019d42d4675c1c65303df911f0b630f43aedd91c7c8b1fae1fea6'
os.environ.setdefault('E', str(E))
os.environ.setdefault('RELEASE', str(E.parents[1]/'datasets/navigation-benchmarks-20261125'))
os.environ.setdefault('W', str(ROOT/'runtime'))
RUNTIME = Path('/amax/lijingxuan/glmap-runtime/hssd-paired-20261126')
SIM = RUNTIME/'sim025/lib/python3.9/site-packages'
sys.path[:0] = [str(RUNTIME/'src/habitat-lab-0.2.5/habitat-lab'),
               str(SIM/'habitat_sim-0.2.5-py3.9-linux-x86_64.egg'), str(SIM),
               str(E/'known-mesh-external-v1'), str(E/'visibility-endpoint-v1/ray-deps')]
from run_scene import habitat, read_write, inputs as development_inputs

VERIFIED_PROTOCOLS={}
def verify_protocol(method):
    spec=json.loads((ROOT/'frozen-native-protocol.json').read_text())['methods'][method]
    for filename,expected in spec['file_sha256'].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==expected,filename
    VERIFIED_PROTOCOLS[method]=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    print('FROZEN_PROTOCOL_VERIFIED',method,VERIFIED_PROTOCOLS[method],flush=True)

def inputs(scene, control=False):
    if control:
        assert scene == '102343992'
        return development_inputs('hssd', scene, ['0'])
    raw = (FRESH/'fresh-frozen.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MANIFEST_HASH
    manifest = json.loads(raw)
    spec = importlib.util.spec_from_file_location('fresh_input_2026', E/'paper-fairness-holdout-v1/independent_input.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = FRESH
    return module.inputs('hssd-holdout', scene, manifest['tasks'][scene])

def reset(env, episode):
    key = episode.scene_id + '/' + episode.episode_id
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (2**31 - 1)
    env.current_episode = episode
    env.seed(seed)
    obs = env.reset()
    state = env.sim.get_agent_state()
    assert np.linalg.norm(state.position - episode.start_position) < .001
    initial = float(env.get_metrics()['distance_to_goal'])
    assert math.isfinite(initial) and initial > 0
    return obs, initial, seed

def save(env, episode, initial, actions, positions, method, scene, control, details):
    metrics = env.get_metrics()
    hit = int(metrics['success'])
    distance = float(metrics['distance_to_goal'])
    spl = float(metrics['spl'])
    length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    assert len(positions) == len(actions)+1 and 0 < len(actions) <= 500
    assert hit == int(actions[-1] == 0 and distance < .1)
    assert abs(spl - hit*initial/max(initial,length)) < 1e-4
    out = ROOT/('controls' if control else 'results')/method/scene
    out.mkdir(parents=True, exist_ok=True)
    row = dict(method=method, scene=scene, episode=episode.episode_id,
               category=episode.object_category, initial=initial, success=hit, spl=spl,
               final=distance if math.isfinite(distance) else None, length_m=length,
               actions=actions, positions=positions, manifest_sha256=MANIFEST_HASH,
               method_protocol_sha256=VERIFIED_PROTOCOLS.get(method),
               **details)
    target = out/(episode.episode_id+'.json.gz')
    tmp = target.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(row, allow_nan=False).encode()))
    tmp.replace(target)
    print('EPISODE_COMPLETE', method, scene, episode.episode_id, hit, spl, flush=True)
    return row

def camera_mask(rays, sensor_state, hfov, height, width, target_ids):
    import quaternion
    yy, xx = np.mgrid[:height, :width]
    focal = width/(2*np.tan(np.deg2rad(hfov)/2))
    dirs = np.stack(((xx+.5-width/2)/focal, -(yy+.5-height/2)/focal,
                     -np.ones_like(xx)), axis=-1).reshape(-1,3)
    dirs = dirs @ quaternion.as_rotation_matrix(sensor_state.rotation).T
    directions = np.ascontiguousarray(dirs, dtype='f4')
    origins = np.ascontiguousarray(np.broadcast_to(sensor_state.position, dirs.shape), dtype='f4')
    hit = rays.scene.run(origins, directions, output=1)['primID']
    valid = hit >= 0
    mask = np.zeros(len(hit), bool)
    mask[valid] = np.isin(rays.owners[hit[valid]], target_ids)
    return mask.reshape(height, width)
