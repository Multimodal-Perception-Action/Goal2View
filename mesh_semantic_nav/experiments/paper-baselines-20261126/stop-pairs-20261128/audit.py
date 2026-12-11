"""Pair archived rollouts without exposing evaluator labels to any policy."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
CAP = E / 'known-category-factor-v1'
GRID = E / 'visibility-endpoint-v1'
ACTIONS = {0:'stop',1:'move_forward',2:'turn_left',3:'turn_right'}


def compare(dataset,key,protocol,source,off,on,pool,digest):
    def actions(r):
        return [ACTIONS.get(a,a) for a in r['actions']]
    a,b = actions(off),actions(on)
    n = min(len(a),len(b))
    k = next((i for i in range(n) if a[i]!=b[i]),n)
    err = max(math.dist(p,q) for p,q in zip(off['positions'][:k+1],on['positions'][:k+1]))
    if err>1e-3:
        raise ValueError((key,k,err))
    different = k<n
    direct = different and a[k]=='stop' and k==len(a)-1 and b[k]!='stop'
    old,new = off['success'],on['success']
    delta = ('rescued' if new else 'lost') if old!=new else ('both_hit' if old else 'both_miss')
    if direct:
        assert math.dist(off['positions'][k],off['positions'][-1])<1e-3
        assert old == int(off['final'] is not None and off['final']<.1)
    stop_idx = off.get('stop_candidate')
    plans0 = off.get('plans',off.get('trace',[]))
    plans1 = on.get('plans',on.get('trace',[]))
    def oid(plan):
        return plan.get('object_id',plan.get('instance_node'))
    data = dict(dataset=dataset,key=key,protocol=protocol,source=source,classification=delta,off_hit=old,on_hit=new,
                first_difference_step=k if different else '',off_action=a[k] if different else '',on_action=b[k] if different else '',
                directly_tested_stop=int(direct),common_prefix_error_m=err,
                off_final_m=off['final'],on_final_m=on['final'],off_steps=len(a),on_steps=len(b),
                on_reason=on.get('reason',on.get('stop')) or 'step_limit',
                remaining_actions=len(b)-k if direct else None,
                spent_step_limit=int(len(b)==500 and b[-1]!='stop'),on_excluded=on.get('vetoed',on.get('veto')),
                on_final_move_m=math.dist(on['positions'][k],on['positions'][-1]) if direct else None,
                off_first_owner=oid(plans0[0]) if plans0 else None,
                on_last_plan_owner=oid(plans1[-1]) if plans1 else None,
                plans_off=len(plans0),plans_on=len(plans1),pool_n=None,assessed_good_n=None,
                good_alternatives_at_least_15cm=None,off_stop_owner=None,pool_digest=digest)
    if pool is not None:
        assert on['digest']==off['digest']==digest
        pts,good=pool['points'],pool['good_indices']
        data.update(pool_n=len(pts),assessed_good_n=len(good))
        if direct and stop_idx is not None:
            data.update(off_stop_owner=pool['owners'][stop_idx],
                        good_alternatives_at_least_15cm=sum(math.dist(pts[i],off['positions'][k])>=.15 for i in good))
    return data


def read_record(args):
    ds,kind,path=args
    raw=path.read_bytes()
    rec=json.loads(gzip.decompress(raw) if kind=='cap' else raw)
    out=[]
    if kind=='cap':
        for source,left,right in [('habitat','A','B'),('dual','C','D')]:
            pool=rec['pools'][source]
            out.append(compare(ds,rec['key'],'capped',source,rec['methods'][left],rec['methods'][right],pool,pool['digest']))
    else:
        for source,left,right in [('basic','original','stop'),('visible','select','both')]:
            out.append(compare(ds,rec[left]['key'],kind,source,rec[left],rec[right],None,None))
    for r in out:
        r['archive_file']=str(path.relative_to(E))
        r['archive_sha256']=hashlib.sha256(raw).hexdigest()
    return out


def main():
    dest=HERE/'results'
    dest.mkdir(exist_ok=True)
    work=[]
    for ds in ['hssd','mp3d']:
        paths=sorted((CAP/'episodes'/ds).glob('*/*.json.gz'))
        assert len(paths)=={'hssd':1248,'mp3d':2195}[ds]
        work.extend((ds,'cap',p) for p in paths)
    for split,n in [('val',1248),('blind',22)]:
        paths=sorted((GRID/'runs'/split).glob('*/*.json'))
        assert len(paths)==n,(split,len(paths))
        work.extend(('hssd','grid' if split=='val' else 'holdout_grid',p) for p in paths)
    with ThreadPoolExecutor(12) as pool:
        rows=[row for group in pool.map(read_record,work) for row in group]
    def output(name,subset):
        with (dest/name).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(subset)
    output('all-pairs.csv',rows)
    output('changed-outcomes.csv',[r for r in rows if r['off_hit']!=r['on_hit']])
    output('all-scoring-stops-declined.csv',[r for r in rows if r['directly_tested_stop'] and r['off_hit']])
    grouped=defaultdict(list)
    for r in rows:
        grouped[(r['dataset'],r['protocol'],r['source'])].append(r)
    summary=[]
    for group,records in sorted(grouped.items()):
        assert len(set(r['key'] for r in records))==len(records)
        count=lambda predicate: sum(bool(predicate(r)) for r in records)
        row=dict(dataset=group[0],protocol=group[1],source=group[2],total=len(records),
                 off_hits=count(lambda r:r['off_hit']),on_hits=count(lambda r:r['on_hit']),
                 rescued=count(lambda r:r['classification']=='rescued'),lost=count(lambda r:r['classification']=='lost'))
        for outcome in ['rescued','lost','both_hit','both_miss']:
            direct=[r for r in records if r['classification']==outcome and r['directly_tested_stop']]
            row['direct_'+outcome]=len(direct)
            row['first_action_'+outcome]=dict(Counter(r['on_action'] for r in direct))
            row['terminal_'+outcome]=dict(Counter(r['on_reason'] for r in direct))
        summary.append(row)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    for row in summary:
        print(row['dataset'],row['protocol'],row['source'],*[row[k] for k in ['off_hits','on_hits','rescued','lost','direct_rescued','direct_lost','direct_both_hit','direct_both_miss']],flush=True)

if __name__=='__main__':
    main()
