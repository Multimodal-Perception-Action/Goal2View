import fcntl
import json
from pathlib import Path
import subprocess
import time
D=Path(__file__).resolve().parent
names={f"{s}-{phase}.json" for s in ("mp3d","hssd") for phase in ("pilot","full")}
done=set()
with (D/"publish.lock").open("a") as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while names-done:
    ready={k for k in names-done if (D/"results"/k).is_file()}
    if ready:
       with (D/"logs"/"global-readout.log").open("a") as out:
          p=subprocess.run(["python3",str(D.parent/"cohort_readout.py")],stdout=out,stderr=subprocess.STDOUT)
       if p.returncode==0:
          done.update(ready)
          print("refreshed",sorted(done),flush=True)
    if names-done:time.sleep(45)
