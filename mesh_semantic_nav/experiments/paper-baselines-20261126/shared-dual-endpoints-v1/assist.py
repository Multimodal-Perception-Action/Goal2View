"""Process later untouched buildings in parallel, using the same evaluator and scene locks."""
import concurrent.futures
import json
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
base=HERE/'fixed'
assert (base/'pilot-passed.json').is_file()
jobs=[]
for ds in ('hssd','mp3d'):
    scenes=json.loads((HERE.parent/'known-mesh-external-v1'/('freeze-'+ds+'.json')).read_bytes())['full']
    # Legacy workers started before scene locks were installed already own logged buildings.
    unstarted=[s for s in reversed(list(scenes)) if not (base/'logs'/('full-'+ds+'-'+s+'.log')).exists()]
    jobs.append([(ds,s) for s in unstarted])
import itertools
plan=[job for pair in itertools.zip_longest(*jobs) for job in pair if job]
def execute(job):
    ds,scene=job
    path=base/'logs'/('assist-'+ds+'-'+scene+'.log')
    with path.open('a') as stream:
        subprocess.run(['bash',str(HERE.parent/'mp3d-objectnav-transfer-v1'/'stage.sh'),
                        str(HERE/'fixed.py'),ds,scene,'full'],stdout=stream,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(execute,plan))
