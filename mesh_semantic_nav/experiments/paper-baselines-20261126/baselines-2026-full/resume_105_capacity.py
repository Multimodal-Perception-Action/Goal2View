"""Reduce only this task's 105 workers after another job occupies GPU 6."""
import json,os,signal,subprocess,time
from pathlib import Path
shared=Path('/storage/users/zejian/dualstance-review-20261201-105')
alias=Path('/amax/zejian/dualstance-review-20261201/baselines-2026-full');root=alias.resolve()
allowed={str(p/name) for p in [alias,root] for name in ['distributed_worker.py','ovseg_transfer.py']}
def active():
    found={}
    for p in Path('/proc').glob('[0-9]*'):
        try:a=(p/'cmdline').read_bytes().decode().split('\0');s=(p/'stat').read_text().split(') ',1)[1].split()[0]
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if s!='Z' and len(a)>2 and a[1]=='-u' and a[2] in allowed:found[int(p.name)]=a[2]
    return found
processes=active();assert processes
parent=[pid for pid,path in processes.items() if path.endswith('/distributed_worker.py')];assert len(parent)==1
os.kill(parent[0],signal.SIGTERM);time.sleep(1)
for pid in active():
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
begin=time.monotonic()
while active():assert time.monotonic()-begin<180;time.sleep(1)
path=shared/'coordination/distributed-plan.json';plan=json.loads(path.read_text())
plan['hosts']['105'].update(gpus=[4,4,4,4,0,0],lanes=6,gpu_worker_counts={'4':4,'0':2},
    resource_note='GPU 6 became occupied by another job. Use four lanes on GPU 4 and two on GPU 0, retaining substantial free VRAM. Only this task\'s processes were restarted; atomic completed records are preserved.')
tmp=path.with_suffix('.updated.tmp');tmp.write_text(json.dumps(plan,indent=2));tmp.replace(path)
(shared/'resource-adjustment-105.json').write_text(json.dumps(dict(stopped_processes=processes,
    completed=len(list((shared/'results').glob('*/*/*/*.json.gz'))),new_gpu_worker_counts={'4':4,'0':2},policy_change=False),indent=2))
with (shared/'distributed-105.log').open('a') as log:
    log.write('\nRESUME_AT_SIX_LANES_AFTER_GPU_6_BECAME_OCCUPIED\n');log.flush()
    p=subprocess.Popen(['bash',str(shared/'run_on_105.sh'),'-u',str(alias/'distributed_worker.py'),'105'],stdout=log,stderr=subprocess.STDOUT)
print('105_RESUMED_SIX_LANES',p.pid,flush=True)
