"""Freeze all official MP3D discordances and decompose the full-cohort SPL difference."""
import csv
import json
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CAT=ROOT.parent/'category-all-standpoints-v1'
src=CAT/'results/full-episodes.csv'
with src.open() as f:rows=[r for r in csv.DictReader(f) if r['dataset']=='mp3d' and r['method'] in ('ours','partnr_shared')]
data={m:{r['episode']:r for r in rows if r['method']==m} for m in ('ours','partnr_shared')}
ours,part=data.values()
assert len(rows)==4390 and len(ours)==2195 and ours.keys()==part.keys()
jobs={}
groups={}
for k,a in ours.items():
    b=part[k]
    assert a['candidate_sha256']==b['candidate_sha256']
    res=(int(a['success']),int(b['success']))
    c=groups.setdefault(str(res),dict(n=0,spl_delta=0.,ours_m=0.,part_m=0.))
    c['n']+=1
    c['spl_delta']+=(float(b['spl'])-float(a['spl']))/len(ours)
    c['ours_m']+=float(a['length_m'])
    c['part_m']+=float(b['length_m'])
    if res[0]!=res[1]:
        scene,i=k.split('/')
        jobs.setdefault(scene,[]).append(i)
assert groups['(1, 0)']['n']==15 and groups['(0, 1)']['n']==85 and len(jobs)==11
payload=dict(full_csv_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),jobs=jobs,groups=groups)
out=ROOT/'manifest.json'
if out.exists():assert json.loads(out.read_text())==payload
else:out.write_text(json.dumps(payload,indent=2))
