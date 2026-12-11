"""Detached, resumable pilot-to-full campaigns, sharded across independent buildings."""
import concurrent.futures as cf
import fcntl
import itertools
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
DATA=('hssd','mp3d')

def launch(lane,workers):
    out=HERE/lane
    logs=out/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    guard=(out/'lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest={d:json.loads((HERE.parent/'known-mesh-external-v1'/('freeze-'+d+'.json')).read_bytes()) for d in DATA}
    for phase,expected in [('pilot',(12,12)),('full',(1248,2195))]:
        assert tuple(sum(map(len,manifest[d][phase].values())) for d in DATA)==expected
        def one(job):
            ds,scene=job
            ids=manifest[ds][phase][scene]
            with (logs/(phase+'-'+ds+'-'+scene+'.log')).open('a') as log:
                subprocess.run(['bash',str(HERE.parent/'mp3d-objectnav-transfer-v1/stage.sh'),
                                str(HERE/'episode.py'),lane,ds,scene,phase],stdout=log,stderr=log,check=True)
            for i in ids:
                assert (out/'episodes'/ds/scene/(i+'.json.gz')).stat().st_size
            print(phase,ds,scene,len(ids),flush=True)
        jobs=[[(d,s) for s,v in manifest[d][phase].items() if v] for d in DATA]
        interleaved=[j for pair in itertools.zip_longest(*jobs) for j in pair if j]
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            for future in cf.as_completed([pool.submit(one,j) for j in interleaved]):future.result()
        (out/(phase+'-passed.json')).write_text(json.dumps(dict(zip(DATA,expected))))
    print('complete',lane,flush=True)

if __name__=='__main__':launch(sys.argv[1],int(sys.argv[2]))
