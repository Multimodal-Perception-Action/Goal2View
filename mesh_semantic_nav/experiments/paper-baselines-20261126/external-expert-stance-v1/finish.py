"""Finish file-based audits as soon as the relevant independent results exist."""
import hashlib
import json
import time
from campaign import ROOT,DATASETS
from canonical import run
from paired import compare

def main():
    for phase in ('pilot','full'):
        pending={(ds,m) for ds in DATASETS for m in ('partnr','mteqa','visibility','mteqa224')}
        while pending:
            for ds,m in tuple(pending):
                stamp=ROOT/'readout'/('-'.join((ds,m,phase))+'.json')
                if not stamp.exists():continue
                # Batch-level evidence exists after native-resolution evaluation of that scene.
                if m=='partnr' and not (ROOT/'readout'/(ds+'-mteqa224-'+phase+'.json')).exists():continue
                run(ds,m,phase)
                pending.remove((ds,m))
            if pending:time.sleep(30)
    files=list(ROOT.glob('*.py'))+[ROOT/'PROTOCOL.md']+list((ROOT/'sources').glob('*.py'))
    path=ROOT/'readout'/'complete-reproducibility-digests.json'
    path.write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
if __name__=='__main__':main()

