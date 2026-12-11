"""Fix the handoff protocol and exact task/source hashes before any hybrid outcomes."""
import csv,hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NATIVE=Path('/amax/zejian/dualstance-review-20261201/baselines-2026-full')
E=Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
manifest=json.loads((NATIVE/'full-manifest.json').read_text())
methods=['ovsegdt_gt_mask','threediff_mesh_stop']
assert not (ROOT/'frozen-protocol.json').exists(),'Never overwrite a frozen protocol'
code=[ROOT/'hybrid_worker.py',NATIVE/'native2026_common.py',
 E/'final-stop-height-v1/run.py',E/'final-stop-height-v1/frozen_nav.py',E/'final-stop-height-v1/frozen_policy.py',
 E/'mp3d-multifloor-v1/surface.py',E/'instance-observability-v1/observability.py',
 E/'known-mesh-external-v1/run_scene.py',E/'visibility-endpoint-v1/evaluate.py',
 E/'visible-stop-147-independent-v1/context147.py']
pools={};tasks=manifest['tasks']
for ds,scenes in tasks.items():
    for scene,ids in scenes.items():
        categories={manifest['references']['/'.join([ds,scene,eid])]['category'] for eid in ids}
        for category in categories:
            p=E/'pool-planner-cross-v1/cache-route'/ds/scene/(category.replace('/','_')+'.npz')
            pools[str(p)]=digest(p)
rows=list(csv.DictReader((NATIVE/'comparison/full-2026-episodes.csv').open()))
assert len(rows)==6886
traces={'/'.join(r[k] for k in ['method','dataset','scene','episode']):r['trace_sha256'] for r in rows}
assert len(traces)==6886
alias=ROOT/'independent-traces';assert not alias.exists();alias.symlink_to(NATIVE/'results',target_is_directory=True)
protocol=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),methods=methods,tasks=tasks,
    manifest_sha256=digest(NATIVE/'full-manifest.json'),baseline_summary_sha256=digest(NATIVE/'comparison/full-results.json'),
    baseline_protocol_sha256=digest(NATIVE/'frozen-native-protocol.json'),baseline_trace_sha256=traces,
    code_sha256={str(p):digest(p) for p in code},pool_sha256=pools,
    handoff=dict(stop='Intercept the native STOP intent before executing it.',
        stall='At each action decision, append the current position to a 48-position deque. Trigger when displacement between its first/last positions is <0.45m and the largest distance to its final position is <1.0m. Same constants as the frozen DualStance ordinary-approach stall test.',
        suffix='Instantiate unchanged final no_stop_check DualStance from the actual handoff pose, on the existing common multi-height stance pool. Continue within the original total 500-action budget.',
        no_handoff='Execute and score the unchanged native trajectory when neither trigger occurs before the budget expires.'),
    execution=dict(prefix='Replay the already-audited frozen native actions while asserting every prefix position matches. Before the branch there is no policy intervention; native camera, action space, initial pose, seed and simulator are unchanged.',
        sensors='Native sensors retained throughout; the geometric suffix uses the common DualStance virtual-camera visibility model and original stance pool.',
        scoring='Same Habitat evaluator, STOP strictly within 0.1m geodesic of an official viewpoint; HSSD SR n=1248/SPL n=1217, MP3D n=2195 for both.',
        policy_inputs='Handoff uses only native action intent and actual position history; no success, SPL, official viewpoints or scorer distances.'),
    interpretation='Learned-policy execution-prefix handoff, distinct from the six geometric methods that retain their stance score or routing backend. Both changes share the DualStance pool/controller but have different integration interfaces.',
    controls={'hssd':{'scene':'102343992','ids':['0']},'mp3d':{'scene':'2azQ1b91cZZ','ids':['37']}})
(ROOT/'frozen-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
(ROOT/'logs').mkdir(exist_ok=True);(ROOT/'controls').mkdir(exist_ok=True)
print('PROTOCOL_FROZEN',digest(ROOT/'frozen-protocol.json'),len(traces),'baselines;',len(pools),'pools',flush=True)
