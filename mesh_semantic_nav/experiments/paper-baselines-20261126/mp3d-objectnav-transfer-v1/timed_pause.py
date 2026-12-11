"""Pause only this user's processes in this MP3D experiment and resume the same processes."""
import datetime as dt,json,os,signal,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def identity(pid):
    path=Path('/proc')/str(pid)
    parts=(path/'stat').read_text().rsplit(')',1)[1].split()
    return (int(parts[19]),parts[0],int(parts[1]))
def main():
    import fcntl
    logdir=D/'pause';logdir.mkdir(exist_ok=True)
    lock=(logdir/'timer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    token=str(int(time.time()))
    record=logdir/(token+'.json')
    own=set();p=os.getpid()
    while p>1:
        own.add(p)
        try:p=identity(p)[2]
        except OSError:break
    paused={}
    def snapshot():
        return {'start':started,'resume_at':deadline_utc,'seconds':600,'processes':paused,'updated':now()}
    def save(state):
        temp=record.with_suffix('.tmp');temp.write_text(json.dumps(dict(snapshot(),state=state),indent=2));temp.replace(record)
    def resume():
        for pid,stamp in paused.items():
            try:
                if identity(pid)[0]==stamp:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
            except FileNotFoundError:pass
    started=now();deadline_utc=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=600)).isoformat()
    try:
        allow=True
        while allow:
            allow=False
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():continue
                pid=int(proc.name)
                if pid in own or pid in paused:continue
                try:
                    if proc.stat().st_uid!=os.getuid():continue
                    cwd=(proc/'cwd').resolve(strict=True)
                    if cwd!=D and D not in cwd.parents:continue
                    stamp,state,ppid=identity(pid)
                    if state in ('T','t','Z','X'):continue
                    os.kill(pid,signal.SIGSTOP);paused[pid]=stamp;allow=True
                except (PermissionError,FileNotFoundError,ProcessLookupError):continue
        started=now();deadline_utc=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=600)).isoformat()
        save('paused');print('paused',len(paused),started,deadline_utc,flush=True)
        time.sleep(600)
    finally:
        resume();save('resumed');print('resumed',len(paused),now(),flush=True)
if __name__=='__main__':main()

