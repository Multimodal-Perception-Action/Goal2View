"""Original metrics, paired gains/losses and building bootstrap. No imports from policy."""
import csv,gzip,json,math,statistics,random,sys
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root=Path(__file__).resolve().parent;e=root.parent
out=root/'results';out.mkdir(exist_ok=True)
prior=e/'visible-stop-147-independent-v1/results'
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def interval(rows,reference):
    groups=defaultdict(lambda:[0,0,0,0.])
    for x in rows:
        g=groups[x['key'].split('/')[0]];g[0]+=1;g[1]+=x['hit']-x[reference]
        if x['spl'] is not None:g[2]+=1;g[3]+=x['spl']-x[reference+'_spl']
    g=list(groups.values());rng=random.Random(1941)
    sr=[];spl=[]
    for i in range(5000):
        n,k,v,s=map(sum,zip(*rng.choices(g,k=len(g))));sr.append(100*k/n)
        if v:spl.append(s/v)
    return [[sorted(t)[int(.025*len(t))],sorted(t)[min(len(t)-1,int(.975*len(t)))]] for t in [sr,spl]]
def main(stage,dataset=None):
    f=json.loads((root/'protocol.json').read_bytes())
    baseline={(x['dataset'],x['key']):x for x in csvrows(prior/'all-methods-paired.csv')}
    fail={x['key']:x['attribution'] for x in csvrows(prior/'audit147-final.csv')}
    summary={};rows=[]
    for ds,sets in f['tasks'].items():
        if dataset and ds!=dataset:continue
        keys=[s+'/'+i for s,ids in sets[stage].items() for i in ids]
        assert len(keys)==len(set(keys));summary[ds]={}
        for method in f['methods']:
            def read(k):
                old=baseline[ds,k];t=json.loads(gzip.decompress((root/'runs'/method/ds/(k+'.json.gz')).read_bytes()))
                assert t['protocol']==f['policy_sha256'] and t['key']==k and t['method']==method and t['category']==old['category']
                assert len(t['actions'])+1==len(t['positions']) and 1<=len(t['actions'])<=500
                assert t['success']==int(t['actions'][-1]=='stop' and t['final'] is not None and t['final']<.1)
                valid=t['initial'] is not None and t['initial']>0
                assert valid==bool(old['old_spl'])
                fmt=lambda x:float(x) if valid else None
                evt=Counter(z['kind'] for z in t['events'])
                return dict(dataset=ds,key=k,category=t['category'],method=method,hit=t['success'],spl=fmt(t['spl']),
                    original=int(old['old']),original_spl=fmt(old['old_spl']),prev=int(old['selection_only_new']),
                    prev_spl=fmt(old['selection_only_new_spl']),mapg=int(old['mapg']),mapg_spl=fmt(old['mapg_spl']),
                    protected=old['protected']=='True',diagnosis=(fail.get(k,'') if ds=='mp3d' else ''),
                    length_m=t['length_m'],prev_m=float(old['selection_only_new_m']),stop=t['stop'] or 'step_limit',
                    actions=len(t['actions']),rescued_controller=evt['recover']>0,view_switch=evt['view_switch']>0)
            with ThreadPoolExecutor(max_workers=10) as pool:g=list(pool.map(read,keys))
            assert any(x['length_m']>.25 for x in g);rows.extend(g);v=[x for x in g if x['spl'] is not None]
            avg=statistics.mean
            u=dict(n=len(g),valid=len(v),hits=sum(x['hit'] for x in g),sr=avg(x['hit'] for x in g),spl=avg(x['spl'] for x in v),
                gain_vs_prev=sum(x['hit']>x['prev'] for x in g),loss_vs_prev=sum(x['hit']<x['prev'] for x in g),
                only_new=sum(x['hit']>x['mapg'] for x in g),only_mapg=sum(x['hit']<x['mapg'] for x in g),
                protected_retained=sum(x['protected'] and x['hit'] for x in g),protected_n=sum(x['protected'] for x in g),
                audited_recovered=sum(bool(x['diagnosis']) and x['hit'] for x in g),by_cause=dict(Counter(x['diagnosis'] for x in g if x['hit'] and x['diagnosis'])),
                recoveries=sum(x['rescued_controller'] for x in g),view_switches=sum(x['view_switch'] for x in g))
            for ref in ['prev','mapg','original']:
                u[ref]=[sum(x[ref] for x in g),avg(x[ref+'_spl'] for x in v)]
                if stage=='full':u[ref+'_ci']=interval(g,ref)
            summary[ds][method]=u
    tag=stage+('-'+dataset if dataset else '')
    save(tag+'-paired.csv',rows)
    (out/(tag+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False))
    print({ds:{m:[x['hits'],x['n'],round(x['spl'],4)] for m,x in s.items()} for ds,s in summary.items()},flush=True)
if __name__=='__main__':main(*sys.argv[1:])
