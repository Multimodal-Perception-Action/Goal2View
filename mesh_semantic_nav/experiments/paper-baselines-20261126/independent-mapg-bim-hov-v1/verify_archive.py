"""Verify a downloaded trajectory archive against the task-level CSV, without extracting it."""
import csv
import gzip
import hashlib
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT/'results'/'episodes.csv').open(newline='', encoding='utf-8') as f:
        rows = {r['trajectory']:r for r in csv.DictReader(f)}
    assert len(rows)==3*(1248+2195)
    seen=set()
    counts=Counter()
    hits=Counter()
    spl_sum=Counter()
    denom=Counter()
    archive=ROOT/'trajectories.tar.gz'
    with archive.open('rb') as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(2**20), b''):
            digest.update(block)
    assert digest.hexdigest()==(ROOT/'trajectories.sha256').read_text().split()[0]
    with tarfile.open(archive, 'r|gz') as bundle:
        for obj in bundle:
            if not obj.isfile():continue
            assert obj.name in rows and obj.name not in seen,obj.name
            seen.add(obj.name)
            row=rows[obj.name]
            data=bundle.extractfile(obj).read()
            assert hashlib.sha256(data).hexdigest()==row['sha256']
            rec=json.loads(gzip.decompress(data))
            k=rec['dataset'],rec['method']
            assert row['key']==rec['key'] and (row['dataset'],row['method'])==k
            assert len(rec['actions'])+1==len(rec['positions'])
            stop=rec['actions'][-1]==0
            assert stop==(rec['reason']=='method_arrived')
            success=int(stop and rec['final'] is not None and rec['final']<.1)
            length=sum(math.dist(x,y) for x,y in zip(rec['positions'],rec['positions'][1:]))
            assert success==rec['success']==int(row['success']) and abs(length-rec['length_m'])<1e-4
            init=rec['initial']
            if init is not None and init>0:
                spl=success*init/max(init,length)
                assert abs(spl-rec['spl'])<1e-4
                denom[k]+=1
                spl_sum[k]+=spl
            counts[k]+=1
            hits[k]+=success
    assert seen==set(rows)
    with (ROOT/'results'/'summary.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['method']=='ours_archived':continue
            k=row['dataset'],row['method']
            assert counts[k]==int(row['n']) and hits[k]==int(row['hits']) and denom[k]==int(row['valid_spl'])
            assert abs(spl_sum[k]/denom[k]-float(row['spl']))<1e-5
    validation=dict(trajectory_files=len(seen),distinct_episodes=len({(r['dataset'],r['key']) for r in rows.values()}),
                    archive_sha256=digest.hexdigest(),all_task_hashes_match=True,all_stop_and_spl_scores_match=True)
    (ROOT/'results'/'trajectory-validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(json.dumps(validation))


if __name__=='__main__':main()
