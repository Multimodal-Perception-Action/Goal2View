"""Summarize paired scene-level scores and keep an immutable pilot report."""
from pathlib import Path
import csv,json
from readout import D,F,names,report
report()
out=D/'results'
rows=list(csv.DictReader((out/'episodes.csv').open()))
table={(r['method'],r['key']):r for r in rows}
def paired(method,s,ids):
    keys=[s+'/'+i for i in ids]
    pairs=[(table['dual',k],table[method,k]) for k in keys if ('dual',k) in table and (method,k) in table]
    own_only=sum(a['success']=='1' and b['success']=='0' for a,b in pairs)
    other_only=sum(a['success']=='0' and b['success']=='1' for a,b in pairs)
    return dict(scene=s,method=method,paired=len(pairs),expected=len(keys),dual_only=own_only,other_only=other_only,
        both_success=sum(a['success']==b['success']=='1' for a,b in pairs),
        both_fail=sum(a['success']==b['success']=='0' for a,b in pairs),
        delta_spl=sum(float(a['spl'])-float(b['spl']) for a,b in pairs)/len(pairs) if pairs else None)
for phase in ['pilot','full']:
    vals=[paired(m,s,ids) for m in names if m!='dual' for s,ids in F[phase].items()]
    with (out/('paired-'+phase+'.csv')).open('w',newline='') as stream:
        w=csv.DictWriter(stream,vals[0]);w.writeheader();w.writerows(vals)

