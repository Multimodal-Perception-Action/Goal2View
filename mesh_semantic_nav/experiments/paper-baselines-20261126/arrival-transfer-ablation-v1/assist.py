"""Process unstarted buildings in reverse order, sharing the frozen worker and episode IDs."""
import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

ROOT=Path(__file__).resolve().parent
E=ROOT.parent

def publish_new(dest,data):
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as tmp:
        tmp.write(data)
        temp_path=Path(tmp.name)
    try:
        try:
            os.link(temp_path,dest)
        except FileExistsError:
            # The forward queue can reach a building after this helper starts it.
            assert json.loads(gzip.decompress(dest.read_bytes()))==json.loads(gzip.decompress(data)),dest
    finally:
        temp_path.unlink()

def work_one(job):
    ds,scene,group,k,n,_=job
    official=ROOT/'logs/full'/group/ds/(scene+'-'+str(k)+'.log')
    if official.exists():return
    log=ROOT/'assist-logs'/group/ds/(scene+'-'+str(k)+'.log')
    log.parent.mkdir(parents=True,exist_ok=True)
    args=['nice','-n','12','bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),str(ROOT/'assist.py'),
          'worker',ds,scene,group,str(k),str(n)]
    with log.open('a') as f:
        rc=subprocess.call(args,stdout=f,stderr=subprocess.STDOUT)
    if rc:raise RuntimeError(str(log))
    print('DONE',ds,scene,group,k,flush=True)

def schedule():
    import campaign
    spec=json.loads((ROOT/'protocol.json').read_bytes())
    assert (ROOT/'pilot.done').read_text()==spec['hash']
    assert campaign.digest(ROOT/'worker.py')==spec['sources'][str((ROOT/'worker.py').relative_to(E))]
    jobs=campaign.jobs(spec,'full')
    # Initially run a different building for each dataset and lane.
    lanes=[]
    for group in campaign.GROUPS:
        for ds in ('hssd','mp3d'):
            lanes.append([j for j in reversed(jobs) if j[0]==ds and j[2]==group])
    def lane(jobs):
        for job in jobs:
            if (ROOT/'full.done').exists():return
            work_one(job)
    # Verify create-without-replacing on this volume before starting optional workers.
    sample=ROOT/'assist-logs/link-probe.gz'
    data=gzip.compress(b'{"ok": true}')
    publish_new(sample,data);publish_new(sample,data)
    with ThreadPoolExecutor(len(lanes)) as ex:
        tasks=[ex.submit(lane,l) for l in lanes]
        for t in tasks:t.result()

if __name__=='__main__':
    if len(sys.argv)>1:
        import worker
        ds,scene,group,k,n=sys.argv[2:]
        worker.atomic=publish_new
        worker.execute('full',ds,scene,group,int(k),int(n))
    else:schedule()

