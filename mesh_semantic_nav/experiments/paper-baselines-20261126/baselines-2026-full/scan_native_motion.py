"""Identify all traces that need simulator replay instead of a no-turn-motion assumption."""
import gzip,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
flags=[];count=0
for p in (ROOT/'results').glob('*/*/*/*.json.gz'):
    payload=p.read_bytes();r=json.loads(gzip.decompress(payload));events=[]
    for i,(a,b,c) in enumerate(zip(r['actions'],r['positions'],r['positions'][1:])):
        if i==0:continue
        distance=math.hypot(c[0]-b[0],c[2]-b[2])
        if distance>=.27 or (a!=1 and distance>=1e-4):events.append(dict(step=i,action=a,horizontal_displacement_m=distance))
    if events:flags.append(dict(method=r['method'],dataset=r['dataset'],scene=r['scene'],episode=r['episode'],trace_sha256=hashlib.sha256(payload).hexdigest(),events=events))
    count+=1
assert count==6886
report=dict(scanned_records=count,flagged_records=len(flags),flags=flags)
(ROOT/'native-motion-flags.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
