"""Native-resolution workers only consume scenes with sealed PARTNR execution records."""
import concurrent.futures as cf
import os
import signal
import time
from collections import deque
from campaign import ROOT,DATASETS,manifest
from campaign_parallel import processes
from native_campaign import one,score
from canonical import run
from paired import compare

def main():
    old=[pid for pid,cwd,args in processes() if cwd==ROOT and args[:3]==[b'python3',b'-u',b'native_campaign.py']]
    assert len(old)<=1
    for pid in old:
        # The superseded submitter must still be waiting, with zero native execution workers.
        assert not any(os.fsencode(ROOT/'native_run.py') in a for i,c,a in processes())
        os.kill(pid,signal.SIGTERM)
        print('Superseded waiting scheduler:',pid,flush=True)
    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        for phase in ('pilot','full'):
            jobs=deque((d,s,phase) for d in DATASETS for s in manifest(d)[phase])
            pending={}
            failed=[]
            while jobs or pending:
                for _ in range(len(jobs)):
                    if len(pending)>=5:break
                    d,s,p=jobs.popleft()
                    gate=ROOT/'episodes'/'partnr'/d/s
                    if phase=='full' and len(list(gate.glob('*.json.gz')))<len(manifest(d)[phase][s]):
                        jobs.append((d,s,p));continue
                    pending[ex.submit(one,(d,s,p))]=(d,s,p)
                if pending:
                    done,_=cf.wait(pending,timeout=12,return_when=cf.FIRST_COMPLETED)
                    for f in done:
                        j=pending.pop(f)
                        if f.result():failed.append(j)
                elif jobs:
                    time.sleep(8)
            status=[score(d,phase) for d in DATASETS]
            print('phase',phase,status,'failed',failed,flush=True)
            if failed or not all(status):return
            for d in DATASETS:
                run(d,'partnr',phase);run(d,'mteqa224',phase)
    for d in DATASETS:
        for b in ('mteqa','partnr','visibility'):
            a=ROOT/'readout'/(d+'-mteqa224-full.csv')
            base=ROOT/'readout'/(d+'-'+b+'-full.csv')
            if base.exists():compare(a,base,d+'-mteqa224-'+b+'-full')
if __name__=='__main__':main()

