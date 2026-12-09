import fcntl
import hashlib
import subprocess
import sys
import time
from io_data import *


def main(pid):
    lock=(ROOT/"launch.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    dependency_files=[PREVIOUS/"pool_run.py",PREVIOUS/"common.py",E/"known-mesh-external-v1"/"run_scene.py"]
    for ds in ("hssd","mp3d"):
        dependency_files.extend([PREVIOUS/"pools-exact"/"readout"/(ds+"-full.csv"),
                                 E/"known-mesh-external-v1"/("freeze-"+ds+".json")])
    freeze=dict(source={p.name:sha(p) for p in ROOT.glob("*.py")},
                upstream={str(p.relative_to(E)):sha(p) for p in dependency_files},
                challenge8=challenge(),rule="two repeated pose/action laps; at closest observed phase within one forward step commit to face and STOP")
    path=ROOT/"repair-freeze.json"
    if path.exists():assert freeze==json.loads(path.read_bytes())
    else:save(path,freeze)
    while not (ROOT/"diagnosis-passed.json").exists():
        try:os.kill(pid,0)
        except ProcessLookupError:raise RuntimeError("replay process exited, check its original logs")
        time.sleep(8)
    subprocess.run([sys.executable,str(ROOT/"replay_report.py")],check=True)
    subprocess.run([sys.executable,"-u",str(ROOT/"batch.py"),"repair","10"],check=True)


if __name__=="__main__":main(int(sys.argv[1]))

