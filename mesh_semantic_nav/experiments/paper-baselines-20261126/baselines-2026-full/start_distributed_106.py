"""Preserve completed records, stop this campaign only, and split remaining tasks."""
import hashlib,json,os,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SHARED=Path('/storage/users/zejian/dualstance-review-20261201-105');COORD=SHARED/'coordination'
audit=json.loads((SHARED/'cross-host-control-audit.json').read_text());assert audit['status']=='passed'
assert not (ROOT/'campaign-status.json').exists()
COORD.mkdir(exist_ok=True);assert not (COORD/'distributed-plan.json').exists()
allowed={str(ROOT/name) for name in ['campaign_full.py','ovseg_transfer.py','floverse_transfer.py']}
def active():
    result={}
    for p in Path('/proc').glob('[0-9]*'):
        try:args=(p/'cmdline').read_bytes().decode().split('\0');state=(p/'stat').read_text().split(') ',1)[1].split()[0]
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if state!='Z' and len(args)>2 and args[1]=='-u' and args[2] in allowed:result[int(p.name)]=args[2]
    return result
processes=active();dispatchers=[p for p,s in processes.items() if s==str(ROOT/'campaign_full.py')]
assert len(dispatchers)==1
for pid in dispatchers:os.kill(pid,signal.SIGTERM)
time.sleep(1)
for pid in active():
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
started=time.monotonic()
while active():
    assert time.monotonic()-started<300,'Inspect remaining old processes before launching';time.sleep(1)
completed={(p.parts[-4],p.parts[-3],p.parts[-2],p.name[:-8]) for p in (ROOT/'results').glob('*/*/*/*.json.gz')}
hosts={'106':dict(gpus=[0,2,3,4,5,6,7],lanes=42,jobs=[]),'105':dict(gpus=[0,4,6],lanes=12,jobs=[])}
loads={h:0 for h in hosts};target_105=int(.35*(6886-len(completed)))
assert audit['eligible_methods']==['ovsegdt_gt_mask']
for original in json.loads((ROOT/'execution-plan.json').read_text())['jobs']:
    job=dict(original);job['ids']=[i for i in job['ids'] if (job['method'],job['dataset'],job['scene'],i) not in completed]
    if not job['ids']:continue
    host='105' if job['dataset']=='mp3d' and job['method'] in audit['eligible_methods'] and loads['105']<target_105 else '106'
    hosts[host]['jobs'].append(job);loads[host]+=len(job['ids'])
keys=[(j['method'],j['dataset'],j['scene'],i) for h in hosts.values() for j in h['jobs'] for i in j['ids']]
assert len(keys)==len(set(keys))==6886-len(completed) and not (set(keys)&completed)
plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),control_audit_status='passed',
          control_audit_sha256=hashlib.sha256((SHARED/'cross-host-control-audit.json').read_bytes()).hexdigest(),
          completed_before_split=len(completed),remaining=len(keys),hosts=hosts,assigned_tasks=loads,
          stopped_processes=processes,policy_change=False,seed_change=False,scoring_change=False)
(ROOT/'distributed-plan.json').write_text(json.dumps(plan,indent=2))
target=COORD/'distributed-plan.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(plan,indent=2));tmp.replace(target)
with (ROOT/'execution-attempts.jsonl').open('a') as f:f.write(json.dumps(dict(kind='distributed_resume',hosts=['106','105'],completed_before_split=len(completed),assigned_tasks=loads,policy_change=False))+'\n')
for script,args,logname in [('distributed_worker.py',['106'],'distributed-106.log'),('merge_distributed.py',[],'distributed-merge.log')]:
    with (ROOT/'logs'/logname).open('a') as log:
        p=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    print('STARTED',script,p.pid,flush=True)
print('DISJOINT_ASSIGNMENT',json.dumps(loads),'COMPLETED_BEFORE',len(completed),flush=True)
