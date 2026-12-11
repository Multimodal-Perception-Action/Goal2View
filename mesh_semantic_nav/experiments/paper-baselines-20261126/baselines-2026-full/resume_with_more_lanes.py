"""Stop only this task's dispatcher/workers, preserve atomic records, resume at 42 lanes."""
import json,os,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
allowed={str(ROOT/name) for name in ['campaign_full.py','ovseg_transfer.py','floverse_transfer.py']}
def active():
    found={}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            args=(p/'cmdline').read_bytes().decode().split('\0')
            state=(p/'stat').read_text().split(') ',1)[1].split()[0]
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if state!='Z' and len(args)>2 and args[1]=='-u' and args[2] in allowed:
            found[int(p.name)]=args[2]
    return found
workers=active();assert workers
dispatchers=[pid for pid,script in workers.items() if script==str(ROOT/'campaign_full.py')]
assert len(dispatchers)==1,dispatchers
record=dict(started_utc=datetime.now(timezone.utc).isoformat(),reason='128 CPU cores, approximately 75% idle, >330 GB available RAM; increase scheduling concurrency only.',
            old_lanes=28,new_lanes=42,processes=workers,
            completed_records_at_restart=len(list((ROOT/'results').glob('*/*/*/*.json.gz'))),
            policy_change=False,seed_change=False,scoring_change=False)
(ROOT/'execution-restart.json').write_text(json.dumps(record,indent=2))
for pid in dispatchers:os.kill(pid,signal.SIGTERM)
time.sleep(1)
for pid,script in active().items():
    assert script in allowed
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
begin=time.monotonic()
while active():
    assert time.monotonic()-begin<900,'Old task processes remain; inspect before resuming'
    time.sleep(1)
record['all_old_processes_stopped_utc']=datetime.now(timezone.utc).isoformat()
record['wait_seconds']=time.monotonic()-begin
(ROOT/'execution-restart.json').write_text(json.dumps(record,indent=2))
assert not (ROOT/'campaign-status.json').exists()
with (ROOT/'execution-attempts.jsonl').open('a') as history:
    history.write(json.dumps(dict(kind='initial_attempt',lanes=28,dispatcher_pid=dispatchers[0],
        plan_created_utc=datetime.fromtimestamp((ROOT/'execution-plan.json').stat().st_mtime,timezone.utc).isoformat(),
        ended_by='planned scheduling-concurrency increase; atomic results preserved'))+'\n')
env=dict(os.environ,EVAL_LANES='42')
with (ROOT/'logs/full-campaign.log').open('a') as log:
    log.write('\nRESUME_WITH_42_LANES\n');log.flush()
    child=subprocess.Popen([sys.executable,'-u',str(ROOT/'campaign_full.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    record['resumed_dispatcher_pid']=child.pid
    (ROOT/'execution-restart.json').write_text(json.dumps(record,indent=2))
    print('RESUMED_WITH_42_LANES',child.pid,flush=True)
    raise SystemExit(child.wait())
