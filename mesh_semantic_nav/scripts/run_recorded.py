"""Retain child exit status even if Kit terminates before Python unwinds."""
import subprocess,sys,json,time,os
from pathlib import Path
path=Path(sys.argv[1]);args=sys.argv[2:]
if args and args[0]=='--':args=args[1:]
import fcntl
locks=path.parent.parent/'locks';locks.mkdir(exist_ok=True)
device=args[args.index('--device')+1] if '--device' in args else 'cuda:0'
lock=(locks/(device.replace(':','_')+'.lock')).open('a')
path.write_text(json.dumps({'state':'waiting_for_project_gpu_lock','device':device}))
fcntl.flock(lock,fcntl.LOCK_EX)
def child_lifetime():
    # Prevent a native Kit child surviving a killed recorder and bypassing lease.
    import ctypes
    ctypes.CDLL(None).prctl(1,9)
started=time.time();p=subprocess.Popen([sys.executable,'-u',*args],preexec_fn=child_lifetime)
path.write_text(json.dumps({'state':'running','child_pid':p.pid,'started':started}))
marker=None
try:code=p.wait(timeout=int(os.environ.get('MESHNAV_JOB_TIMEOUT_S','3600')))
except subprocess.TimeoutExpired:
    p.terminate()
    try:code=p.wait(timeout=10)
    except subprocess.TimeoutExpired:p.kill();code=p.wait()
    marker={'type':'JobWallTimeout','message':'Own child exceeded explicit wall-time limit and was stopped'}
if '--output' in args:
    candidate=Path(args[args.index('--output')+1])/'failure.json'
    if candidate.exists():marker=json.loads(candidate.read_text())
path.write_text(json.dumps({'state':'finished','returncode':code,'failure':marker,'child_pid':p.pid,'wall_s':time.time()-started}))
sys.exit(1 if marker or code<0 else code)
