import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent/'baselines-2026'
base=json.loads((BASE/'frozen-native-protocol.json').read_text())
result={'datasets':{'hssd':{'SR_n':1248,'SPL_n':1217},'mp3d':{'SR_n':2195,'SPL_n':2195}},'methods':{}}
for method,script in [('threediff_mesh_stop','floverse_transfer.py'),('ovsegdt_gt_mask','ovseg_transfer.py')]:
    audits={d:json.loads((ROOT/'controls'/method/(d+'-audit.json')).read_text()) for d in ['hssd','mp3d']}
    assert all(a['status']=='passed' for a in audits.values())
    assert audits['hssd']['previous_native_control_reproduced']
    old=base['methods'][method]
    hashes=dict(old['file_sha256'])
    extra=[ROOT/'native2026_common.py',ROOT/script,ROOT/'full-manifest.json',ROOT/'audit_controls.py']
    if method=='ovsegdt_gt_mask':extra += [ROOT/'ovseg_preflight.py',ROOT/'detectron2_point_features.py',ROOT/'text_cache_full.py',ROOT/'text_embeddings_full.pkl']
    hashes.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in extra})
    for name,digest in hashes.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
    result['methods'][method]={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'full_manifest_sha256':hashlib.sha256((ROOT/'full-manifest.json').read_bytes()).hexdigest(),
        'inherits_135_task_protocol_sha256':hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest(),
        'source_commit':old['source_commit'],'adaptations':old['adaptations'],'controls':audits,
        'changes_for_full_cohorts':['Full frozen validation task lists; same native policy decisions and parameters',
            'Additional MP3D category embeddings from same SigLIP weights; old embeddings unchanged',
            '31 nonfinite HSSD initial distances count in SR and are omitted from SPL, as in the original table',
            'Disjoint episode chunks permit parallel execution; each episode uses its fixed seed'],
        'file_sha256':hashes}
p=ROOT/'frozen-native-protocol.json';assert not p.exists(),'Do not silently replace a frozen protocol'
p.write_text(json.dumps(result,indent=2))
print('FULL_PROTOCOL_FROZEN',flush=True)
