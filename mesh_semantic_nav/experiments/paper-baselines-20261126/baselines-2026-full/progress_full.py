"""Compact read-only campaign progress. Counts are not performance estimates."""
import gzip,json,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
counts={};latest=0
for method in ['ovsegdt_gt_mask','threediff_mesh_stop']:
    counts[method]={}
    for dataset in ['hssd','mp3d']:
        ps=list((ROOT/'results'/method/dataset).glob('*/*.json.gz'))
        counts[method][dataset]=len(ps)
        if ps:latest=max(latest,max(p.stat().st_mtime for p in ps))
log=(ROOT/'logs/full-campaign.log').read_text(errors='replace')
for extra in [ROOT/'logs/distributed-106.log',Path('/storage/users/zejian/dualstance-review-20261201-105/distributed-105.log')]:
    if os.access(extra,os.R_OK):log+='\n'+extra.read_text(errors='replace')
status=ROOT/'campaign-status.json'
postprocess=ROOT/'postprocess-status.json'
controls={}
for method in ['ovsegdt_gt_mask','threediff_mesh_stop']:
    relative=Path(method)/'mp3d/2azQ1b91cZZ/37.json.gz'
    result=ROOT/'results'/relative
    if not result.exists():controls[method]='pending'
    else:
        a=json.loads(gzip.decompress((ROOT/'controls'/relative).read_bytes()))
        b=json.loads(gzip.decompress(result.read_bytes()))
        controls[method]='matched' if all(a[k]==b[k] for k in ['actions','positions','success','spl','final_pose','sensor_poses']) else 'MISMATCH'
result=dict(completed=sum(sum(row.values()) for row in counts.values()),expected=6886,counts=counts,
    seconds_since_latest_result=round(time.time()-latest,1),failed_jobs=[x for x in log.splitlines() if 'JOB_FAILED' in x],
    qualitative_controls=controls,postprocess=json.loads(postprocess.read_text())['status'] if postprocess.exists() else 'not_started',
    campaign_status=json.loads(status.read_text()) if status.exists() else 'running')
if (ROOT/'distributed-plan.json').exists():
    plan=json.loads((ROOT/'distributed-plan.json').read_text())
    journal=ROOT/'execution-host-105.jsonl'
    result['distributed']=dict(assigned_105=plan['assigned_tasks']['105'],assigned_106=plan['assigned_tasks']['106'],
        imported_from_105=len(journal.read_text().splitlines()) if journal.exists() else 0)
print(json.dumps(result))
