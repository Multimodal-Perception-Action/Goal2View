"""Seal a dataset's full scores as soon as all of its episode files exist."""
import time
import gzip
import json
import statistics
from pathlib import Path
from campaign import ROOT,DATASETS,METHODS,manifest
from canonical import read
def main():
    mfs={d:manifest(d)['full'] for d in DATASETS}
    valid={d:read(d)[1] for d in DATASETS}
    dest=ROOT/'readout'/'early-completes'
    dest.mkdir(exist_ok=True)
    pending={(d,m) for d in DATASETS for m in METHODS}
    while pending:
        for ds,m in tuple(pending):
            if not all(len(list((ROOT/'episodes'/m/ds/s).glob('*.json.gz')))>=len(ids) for s,ids in mfs[ds].items()):continue
            rows=[]
            for s,ids in mfs[ds].items():
                for i in ids:
                    key=s+'/'+i
                    fp=ROOT/'episodes'/m/ds/(key+'.json.gz')
                    row=json.loads(gzip.decompress(fp.read_bytes()))
                    assert row['key']==key and row['method']==m
                    assert (row['run']['spl'] is not None)==(key in valid[ds])
                    rows.append(row)
            n=len(rows);hits=sum(r['run']['success'] for r in rows)
            report=dict(n=n,successes=hits,sr=hits/n,spl_n=len(valid[ds]),
                        spl=statistics.mean(r['run']['spl'] for r in rows if r['key'] in valid[ds]))
            (dest/(ds+'-'+m+'.json')).write_text(json.dumps(report,indent=2))
            print(ds,m,report,flush=True)
            pending.remove((ds,m))
        if pending:time.sleep(45)
if __name__=='__main__':main()

