"""One-off dependency: audit this campaign immediately after its last worker exits."""
import fcntl,json,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
guard=(ROOT/'postprocess.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
def status(value,**extra):
    (ROOT/'postprocess-status.json').write_text(json.dumps(dict(status=value,updated_utc=datetime.now(timezone.utc).isoformat(),**extra),indent=2))
try:
    status('waiting_for_full_campaign')
    while not (ROOT/'campaign-status.json').exists():time.sleep(15)
    campaign=json.loads((ROOT/'campaign-status.json').read_text())
    assert campaign['status']=='complete' and not campaign['failures'],'Resolve incomplete campaign jobs before auditing'
    status('auditing')
    with (ROOT/'logs/full-audit.log').open('w') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'summarize_full.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert (ROOT/'full-results-2026-audited.sha256').is_file()
    status('complete',archive='full-results-2026-audited.tar.gz')
    print('POSTPROCESS_COMPLETE',flush=True)
except Exception as exc:
    status('failed',error=str(exc));traceback.print_exc();raise
