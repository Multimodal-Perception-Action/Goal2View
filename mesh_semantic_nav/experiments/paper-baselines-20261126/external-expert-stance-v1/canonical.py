import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from campaign import ROOT,E,manifest
import gzip

def real(s):
    if s is None or s=='':return None
    v=float(s)
    return v if math.isfinite(v) else None
def read(ds):
    ref=E/('hssd-surface-transfer-v1' if ds=='hssd' else 'mp3d-multifloor-v1')/'full-episodes.csv'
    with ref.open() as f:rows={r['key']:r for r in csv.DictReader(f)}
    gs={k for k,r in rows.items() if real(r['initial']) is not None}
    ss={k for k,r in rows.items() if real(r['spl']) is not None}
    assert gs==ss and len(gs)==(1217 if ds=='hssd' else 2195)
    assert all(real(rows[k]['initial'])>0 for k in gs)
    keys={'source':str(ref),'sha256':hashlib.sha256(ref.read_bytes()).hexdigest(),'valid':sorted(gs),'invalid':sorted(set(rows)-gs)}
    (ROOT/'readout'/(ds+'-historical-spl-universe.json')).write_text(json.dumps(keys,indent=2))
    return rows,gs

def run(ds,m,phase):
    historical,valid=read(ds)
    scores=[];selected=0;hits=0;available=0;n=0;stop=0;coverage=True; details=[]
    for scene,ids in manifest(ds)[phase].items():
        for i in ids:
            k=scene+'/'+i
            f=ROOT/'episodes'/m/ds/(k+'.json.gz')
            if not f.exists():return
            r=json.loads(gzip.decompress(f.read_bytes())); t=r['run']
            init=real(r['initial']);oldinit=real(historical[k]['initial'])
            assert (oldinit is None and init is None) or (init is not None and oldinit is not None and abs(init-oldinit)<1e-4),(m,k,init,oldinit)
            value=real(t['spl'])
            assert (value is not None)==(k in valid),(m,k,value)
            if value is not None:
                calculated=t['success']*init/max(init,t['length_m'])
                assert math.isclose(calculated,value,abs_tol=1e-4)
                scores.append(value)
            if m=='partnr':
                af=ROOT/'partnr-sampler-audit'/ds/(k+'.json.gz')
                if af.exists():
                    audit=json.loads(gzip.decompress(af.read_bytes()))
                    assert (r['selected'],t['success'])==(audit['selected'],audit['hit'])
                    avail=audit['candidate_has_qualified']
                else:coverage=False;avail=None
            else:avail=r['available']
            n+=1;available+=int(bool(avail));selected+=int(r['selected']);hits+=t['success'];stop+=int(t['actions'][-1]==0)
            details.append([k,oldinit,init,k in valid,value,avail,r['selected'],t['success'],t['length_m']])
    tag='-'.join((ds,m,phase,'canonical'))
    out=dict(episodes=n,spl_denominator=len(scores),historical_spl_keys_matched=True,hits=hits,sr=hits/n,spl=statistics.mean(scores),
        candidate_has_qualified=available if coverage else None,selected_qualified=selected,issued_stop=stop,
        candidate_definition='all unique points tested by author NavMesh sampler' if m=='partnr' else 'frozen matched wide pool')
    dest=ROOT/'readout'/(tag+'.json')
    dest.write_text(json.dumps(out,indent=2))
    with dest.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['key','historical_initial','current_initial','valid_spl','official_spl','any_qualified_candidate','selected_qualified','actual_success','path_m']);writer.writerows(details)
    print(ds,m,phase,out)
if __name__=='__main__':
    phase=sys.argv[1]
    for ds in ('hssd','mp3d'):
        for m in ('partnr','mteqa','visibility','mteqa224'):run(ds,m,phase)

