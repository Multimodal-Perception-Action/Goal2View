"""Independently replay all pilot actions with exhaustive point scoring and compare."""
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
import itertools
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
if len(sys.argv)>1:
    from episode import METHODS,run
    METHODS['reference']=('mt_eqa_224',)
    run('reference',sys.argv[1],sys.argv[2],'pilot')
else:
    from view_assist import jobs
    while not (ROOT/'view/pilot-passed.json').is_file():time.sleep(15)
    def exec_scene(j):
        ds,scene,ids=j
        with (ROOT/'view/logs'/('verify-traces-'+ds+'-'+scene+'.log')).open('a') as log:
            subprocess.run(['bash',str(ROOT.parent/'mp3d-objectnav-transfer-v1/stage.sh'),
                       str(ROOT/'validate_traces.py'),ds,scene],stdout=log,stderr=log,check=True)
        for i in ids:
            suffix=Path('episodes')/ds/scene/(i+'.json.gz')
            with gzip.open(ROOT/'reference'/suffix) as f: exact=json.load(f)
            with gzip.open(ROOT/'verify'/suffix) as f: accelerated=json.load(f)
            assert exact==accelerated,(ds,scene,i)
        return len(ids)
    with ThreadPoolExecutor(max_workers=4) as pool: counts=list(pool.map(exec_scene,itertools.chain(*jobs('pilot'))))
    assert sum(counts)==24
    (ROOT/'iou-checks'/'actions.json').write_text(json.dumps(dict(pilot=24,all_fields_equal=True)))
    print('24 independent complete pilot traces match',flush=True)
