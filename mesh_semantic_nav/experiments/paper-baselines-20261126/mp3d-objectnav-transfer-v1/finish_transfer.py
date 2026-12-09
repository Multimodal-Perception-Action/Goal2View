"""Wait for every frozen episode in its final input version, then verify and export results."""
import datetime as dt,json,os,subprocess,sys,time,tarfile
from pathlib import Path
from publish_transfer import D,A,METHODS,F,collect
from report_transfer import report
def main():
    result=D/'paired-release';result.mkdir(exist_ok=True)
    prev=None
    while True:
        counts={}
        for m in METHODS:
            root=A if m in ['conceptgraphs','ovsg','clio'] else D
            n=0
            for s in F['full']:
                path=root/'runs'/m/s
                if path.is_dir():n+=sum(x.name.endswith('.json') for x in os.scandir(path))
            counts[m]=n
        status=dict(time_utc=dt.datetime.now(dt.timezone.utc).isoformat(),expected=2195,completed=counts)
        t=result/'progress.tmp';t.write_text(json.dumps(status));t.replace(result/'progress.json')
        if counts!=prev:print(status,flush=True);prev=counts
        if all(x==2195 for x in counts.values()):break
        if any(x>2195 for x in counts.values()):raise ValueError(status)
        time.sleep(30)
    collect();report()
    with tarfile.open(result/'mp3d-paired-results.tar.gz.tmp','w:gz') as archive:
        for name in ['summary.csv','episodes.csv','paired.csv','per-scene.csv','audit.json','MP3D-ObjectNav-实验结果.md']:
            archive.add(result/name,arcname=name)
        archive.add(A/'results/view-registration.json',arcname='view-registration.json')
    (result/'mp3d-paired-results.tar.gz.tmp').replace(result/'mp3d-paired-results.tar.gz')
    print('Verified final package',flush=True)
if __name__=='__main__':main()

