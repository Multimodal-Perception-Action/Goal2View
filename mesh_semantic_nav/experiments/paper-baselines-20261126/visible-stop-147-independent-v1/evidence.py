"""Descriptive analysis of archived diagnosis; independent of the online policy."""
from pathlib import Path
import collections,json,gzip,numpy as np,sys
r=Path(__file__).resolve().parent;e=r.parent
records=[json.load(gzip.open(p)) for p in (r/'audit').glob('*/*.gz')]
data=collections.defaultdict(list)
for s in sorted({x['key'].split('/')[0] for x in records}):
    with np.load(e/'mp3d-objectnav-transfer-v1/maps/known'/(s+'.samples.npz')) as f:
        samples={int(k):f[k] for k in f}
    for x in records:
        if not x['key'].startswith(s+'/'):continue
        def desc(side):
            oid=x[side]['stop_oid'];p=np.array(x['stop_position' if side=='ours' else 'mapg_stop_position'])
            a=samples[oid];ext=np.ptp(a,axis=0); flat=a[:,[0,2]]; val,vec=np.linalg.eigh(np.cov(flat.T))
            direction=p[[0,2]]-flat.mean(0);rad=np.linalg.norm(direction)
            facing=abs(direction@vec[:,0])/max(rad,.0001)
            return np.array([np.sqrt(max(val[1],0))*3.46,ext[1],np.sqrt(max(val[0],0))*3.46,rad,facing,abs(a[:,1].mean()-(p[1]+1.25))])
        for key in [x['attribution'],(x['attribution'],x['category'])]:
            data[str(key)].append((desc('ours'),desc('mapg')))
for name,vals in sorted(data.items(),key=lambda x:-len(x[1])):
    if len(vals)>=5:print(name,len(vals),np.median(vals,axis=0).round(2).tolist())
