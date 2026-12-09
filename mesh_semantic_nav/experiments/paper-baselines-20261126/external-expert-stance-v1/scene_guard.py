"""One active writer per policy lane, dataset and building on the same machine."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
from tempfile import gettempdir

@contextmanager
def locked(lane,ds,scene):
    h=hashlib.sha256(str(Path(__file__).resolve().parent).encode()).hexdigest()[:12]
    d=Path(gettempdir())/('meshnav-'+str(os.getuid())+'-'+h)
    d.mkdir(mode=0o700,exist_ok=True)
    if d.stat().st_uid != os.getuid():raise PermissionError(d)
    with (d/(lane+'-'+ds+'-'+scene+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

