"""Separate GPU slots for the three pinned encoders; scenes resume independently."""
import concurrent.futures as cf,json,os,time,subprocess,sys
from layout import *
def done(m,s):
    if m=='clio':return (WORK/'clio-out'/s/'result.json').exists()
    methods=['conceptgraphs','ovsg'] if m=='objects' else [m]
    return all((WORK/'maps'/k/(s+'.json')).exists() for k in methods)
def run(m,s,gpu):
    with (HERE/'logs'/f'map-{m}-{s}.log').open('a') as f:
        subprocess.run(['bash','map_job.sh',m,s,str(gpu)],cwd=HERE,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert done(m,s)
    print('MAP',m,s,flush=True)
def main():
    mode=sys.argv[1];devices=list(map(int,sys.argv[2:]));pending=list(SCENES);jobs={};fail=[]
    if os.environ.get('SUPPLEMENTAL')=='1':pending=list(reversed([s for s in pending if s not in F['pilot']]))
    with cf.ThreadPoolExecutor(len(devices)) as pool:
        while pending or jobs:
            for job in list(jobs):
                if not job.done():continue
                s,g=jobs.pop(job);devices.append(g)
                try:job.result()
                except Exception as e:fail.append(s);print('FAILED',s,str(e),flush=True)
            for s in pending[:]:
                if done(mode,s):pending.remove(s);continue
                if devices and (WORK/'frames'/s/'manifest.json').is_file():
                    g=devices.pop(0);pending.remove(s);jobs[pool.submit(run,mode,s,g)]=(s,g)
            time.sleep(2)
    if fail:raise RuntimeError(fail)
if __name__=='__main__':main()

