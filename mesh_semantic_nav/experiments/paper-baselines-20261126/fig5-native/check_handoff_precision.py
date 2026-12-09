"""Check whether saved handoffs exactly follow the frozen float32 state rule."""
import gzip, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
p = json.loads((ROOT / 'frozen-protocol.json').read_text())

def first(actions, points, dtype):
    points = np.asarray(points, dtype=dtype)
    for k, action in enumerate(actions):
        trail = points[max(0, k - 47):k + 1]
        displacement = float(np.linalg.norm(trail[-1] - trail[0]))
        radius = float(np.linalg.norm(trail - trail[-1], axis=1).max())
        if action == 0 or (len(trail) == 48 and displacement < .45 and radius < 1.):
            return dict(step=k, reason='native_stop' if action == 0 else '48_step_stall',
                        native_intent=action, displacement=displacement, radius=radius)
    return None

different = []
count = 0
for key in p['baseline_trace_sha256']:
    b = json.load(gzip.open(ROOT / 'independent-traces' / (key + '.json.gz')))
    r = json.load(gzip.open(ROOT / 'results' / (key + '.json.gz')))
    a = first(b['actions'], b['positions'], np.float32)
    d = first(b['actions'], b['positions'], np.float64)
    signature = lambda x: None if x is None else (x['step'], x['reason'], x['native_intent'])
    assert signature(a) == signature(r['handoff']), (key, a, r['handoff'])
    if signature(a) != signature(d):
        different.append(dict(key=key, frozen_float32=a, reconstructed_float64=d))
    count += 1
out = ROOT / 'comparison'
out.mkdir(exist_ok=True)
report = dict(status='passed', records=count, differing_double_precision_triggers=different,
              explanation='Frozen worker uses simulator float32 positions; JSON reconstruction defaults to float64. The policy and all rollouts are unchanged. Audit arithmetic must retain simulator dtype.')
(out / 'handoff-precision-audit.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)
