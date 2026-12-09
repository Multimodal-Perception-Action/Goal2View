"""Audit the native per-episode rows before creating the paired MP3D release."""
import collections,csv,hashlib,json,math
from pathlib import Path
D=Path(__file__).resolve().parent;A=D/'aligned-v2'
F=json.loads((D/'frozen/freeze.json').read_bytes())
METHODS={'dual':'双图（可见终点＋停车确认）','hovsg-matched':'HOV-SG 骨架（同终点规则）','habitat-detour':'Habitat/Detour（同终点规则）',
         'clio':'Clio-batch 适配','vlmaps':'VLMaps 适配','conceptgraphs':'ConceptGraphs 适配','ovsg':'OVSG 适配'}
def write_table(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)
def collect():
    out=D/'paired-release';out.mkdir(exist_ok=True)
    metadata=json.loads((A/'results/view-registration.json').read_bytes())
    assert len(metadata)==len(F['full']) and min(x['fraction'] for x in metadata)>.95
    keys={s+'/'+i for s,ii in F['full'].items() for i in ii}
    results={}; summary=[];scene_rows=[];paired=[];initials={};flatten=[]
    for m,name in METHODS.items():
        root=A if m in ['clio','conceptgraphs','ovsg'] else D
        records={}
        for s,ids in F['full'].items():
            for p in (root/'runs'/m/s).glob('*.json'):
                r=json.loads(p.read_bytes());k=s+'/'+p.stem
                assert k==r['key'] and k in keys and r['method']==m and k not in records
                assert 1<=r['steps']<=500 and len(r['positions'])==len(r['actions'])+1==r['steps']+1
                assert r['success']==int(r['actions'][-1]=='stop' and r['final'] is not None and r['final']<.1)
                assert r['spl'] is not None and 0<=r['spl']<=1.00001
                if r['initial']>0:assert abs(r['spl']-r['success']*r['initial']/max(r['initial'],r['length_m']))<1e-4
                identity=(r['category'] if 'category' in r else r['goal'],r['positions'][0],r['initial'])
                if k in initials: assert identity==initials[k],(m,k,identity,initials[k])
                else:initials[k]=identity
                records[k]=dict(method=m,scene=s,episode=p.stem,category=r['goal'],success=r['success'],spl=r['spl'],steps=r['steps'],length_m=r['length_m'],termination=r['stop'])
        results[m]=records;flatten.extend(records.values())
        for stage in ['pilot','full']:
            ks=[s+'/'+i for s,ids in F[stage].items() for i in ids]
            selected=[records[k] for k in ks if k in records];n=len(selected)
            summary.append(dict(method=m,name=name,split=stage,completed=n,expected=len(ks),hits=sum(r['success'] for r in selected),
                sr=sum(r['success'] for r in selected)/n if n else '',spl=sum(r['spl'] for r in selected)/n if n else ''))
        for s,ii in F['full'].items():
            rs=[records[s+'/'+i] for i in ii if s+'/'+i in records];n=len(rs)
            scene_rows.append(dict(method=m,scene=s,done=n,expected=len(ii),success=sum(r['success'] for r in rs),spl=sum(r['spl'] for r in rs)/n if n else ''))
    for m in METHODS:
        if m=='dual':continue
        for s,ii in list(F['full'].items())+[('ALL',None)]:
            compare=keys if ii is None else {s+'/'+i for i in ii}
            a,b=results['dual'],results[m];ks=compare & set(a)&set(b)
            cells=collections.Counter((a[k]['success'],b[k]['success']) for k in ks)
            paired.append(dict(scene=s,method=m,paired=len(ks),expected=len(compare),both=cells[1,1],dual_only=cells[1,0],other_only=cells[0,1],neither=cells[0,0],
                delta_spl=sum(a[k]['spl']-b[k]['spl'] for k in ks)/len(ks) if ks else ''))
    write_table(out/'summary.csv',summary);write_table(out/'per-scene.csv',scene_rows)
    write_table(out/'paired.csv',paired);write_table(out/'episodes.csv',flatten)
    final=all(r['completed']==r['expected'] for r in summary)
    audit=dict(full_complete=final,unique_official_episodes=len(keys),methods=len(results),trajectories=len(flatten),
       frozen_sha256=hashlib.sha256((D/'frozen/freeze.json').read_bytes()).hexdigest(),
       input_alignment={r['scene']:r['fraction'] for r in metadata},coverage={r['method']:r['completed'] for r in summary if r['split']=='full'})
    if final:
        assert len(flatten)==15365
        for m in METHODS:assert set(results[m])==keys
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit),flush=True)
if __name__=='__main__':collect()

