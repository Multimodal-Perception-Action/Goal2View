from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import subprocess
from pathlib import Path
import fcntl

ROOT=Path(__file__).resolve().parent
lock=(ROOT/'driver.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
jobs=json.loads((ROOT/'manifest.json').read_bytes())['jobs']
def work(scene):
    with (ROOT/(scene+'.log')).open('a') as log:
        subprocess.run(['bash',str(ROOT.parent/'mp3d-objectnav-transfer-v1/stage.sh'),str(ROOT/'replay.py'),scene],
                       stdout=log,stderr=log,check=True)
    assert all((ROOT/'episodes'/scene/(i+'.json.gz')).is_file() for i in jobs[scene])
    print(scene,len(jobs[scene]),flush=True)
with ThreadPoolExecutor(max_workers=11) as pool:
    for f in as_completed([pool.submit(work,s) for s in jobs]):f.result()
print('replay complete',flush=True)
