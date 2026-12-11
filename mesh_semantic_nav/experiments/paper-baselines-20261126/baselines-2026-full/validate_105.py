"""Verify copied hashes and exact native-control equivalence before host delegation."""
import gzip,hashlib,json,time
from pathlib import Path
ROOT=Path('/amax/zejian/dualstance-review-20261201/baselines-2026-full')
SHARED=Path('/storage/users/zejian/dualstance-review-20261201-105')
protocol=json.loads((ROOT/'frozen-native-protocol.json').read_text());checked={}
for spec in protocol['methods'].values():
    for filename,expected in spec['file_sha256'].items():
        if filename in checked:continue
        actual=hashlib.sha256(Path(filename).read_bytes()).hexdigest();assert actual==expected,filename
        checked[filename]=actual
(SHARED/'staging-audit.json').write_text(json.dumps(dict(status='passed',unchanged_files=checked,
    archive_sha256=(SHARED/'transfer105-inputs.sha256').read_text().split()[0]),indent=2))
print('ALL_FROZEN_HASHES_PASSED',len(checked),flush=True)
results={};started=time.monotonic()
for method in protocol['methods']:
    rel=Path(method)/'mp3d/2azQ1b91cZZ/37.json.gz'
    while not (ROOT/'controls'/rel).exists():
        assert time.monotonic()-started<3600,'Native control did not finish';time.sleep(10)
    a=json.loads(gzip.decompress((ROOT/'reference-controls'/rel).read_bytes()))
    b=json.loads(gzip.decompress((ROOT/'controls'/rel).read_bytes()))
    checks={k:a[k]==b[k] for k in ['actions','positions','success','spl','final','final_pose','sensor_poses']}
    results[method]=dict(checks=checks,actions=len(b['actions']),success=b['success'],spl=b['spl'])
    print('CONTROL',method,json.dumps(results[method]),flush=True)
eligible=['ovsegdt_gt_mask']
assert all(results[eligible[0]]['checks'].values()),'Delegated OVSegDT control must match exactly'
audit=dict(status='passed',host='105',reference_host='106',methods=results,
           eligible_methods=eligible,excluded_methods=['threediff_mesh_stop'],
           full_manifest_sha256=hashlib.sha256((ROOT/'full-manifest.json').read_bytes()).hexdigest(),
           protocol_sha256=hashlib.sha256((ROOT/'frozen-native-protocol.json').read_bytes()).hexdigest(),
           unchanged_files=len(checked),note='OVSegDT alone is eligible for delegation: its control matches actions, positions, terminal camera poses and scores exactly. ThreeDiff showed an action difference at step 116 and remains entirely on 106.')
(SHARED/'cross-host-control-audit.json').write_text(json.dumps(audit,indent=2))
print('CROSS_HOST_CONTROLS_PASSED',flush=True)
