"""Paired transfer evaluation on original Habitat STOP and finite-path SPL."""
import csv,gzip,json,math,statistics,random,hashlib,sys,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
OUT=ROOT/'results'
LABEL={'mapg':'MAPG','ok_robot':'OK-Robot','bim':'BIM 巡检打分重实现','mt_eqa_224':'MT-EQA 224','partnr_shared':'PARTNR','hovsg':'HOV-SG 骨架','habitat_snap':'Habitat Snap','views_recovery':'本文完整版'}
def csv_load(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def numbers(row):
    def val(x):
        if x in ('','None','nan',None):return None
        v=float(x)
        return v if math.isfinite(v) else None
    return int(row.get('success',row.get('hit'))),val(row['spl']),float(row['length_m'])
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    spec=json.loads((ROOT/'protocol.json').read_bytes())
    precheck='--precheck' in sys.argv
    if not precheck:assert (ROOT/'full.done').read_text()==spec['run_sha256']
    OUT.mkdir(exist_ok=True)
    old={}; independent={};primary={};hashes={}
    for row in csv_load(E/'category-all-standpoints-v1/results/full-episodes.csv'):
        k=(row['dataset'],row['episode']);m=row['method']
        old[k+(m,)]=numbers(row)
        if m=='ours':hashes[k]=row['candidate_sha256']
    for name in ['independent-category-nav-v1','independent-mapg-bim-hov-v1']:
        for row in csv_load(E/name/'results/episodes.csv'):
            m={'mt_eqa':'mt_eqa_224','partnr':'partnr_shared'}.get(row['method'],row['method'])
            independent[row['dataset'],row.get('key',row.get('episode')),m]=numbers(row)
    for row in csv_load(E/'instance-observability-v1/results/full-paired.csv'):
        if row['method']=='views_recovery':primary[row['dataset'],row['key']]=numbers(row)
    assert len(primary)==len(hashes)==3443
    def one(args):
        ds,key,m=args
        with gzip.open(ROOT/'runs'/m/ds/(key+'.json.gz')) as f:r=json.load(f)
        assert r['key']==key and r['method']==m and r['dataset']==ds and r['digest']==hashes[ds,key] and r['protocol']==spec['run_sha256']
        a=r['actions'];pos=r['positions']
        assert 1<=len(a)<=500 and len(pos)==len(a)+1 and r['success']==int(a[-1]==0 and r['final'] is not None and r['final']<.1)
        length=sum(math.dist(x,y) for x,y in zip(pos,pos[1:]));assert abs(length-r['length_m'])<1.e-6
        eligible=r['initial'] is not None and r['initial']>0
        if eligible:assert abs(r['spl']-r['success']*r['initial']/max(r['initial'],length))<1e-4
        ev=Counter(e['kind'] for e in r['events'])
        ih,it,im=independent[ds,key,m];ph,pt,pm=primary[ds,key]
        prior=numbers(r['old_shared']) if 'old_shared' in r else old.get((ds,key,m))
        oh,ot,om=prior if prior else (None,None,None)
        return dict(dataset=ds,scene=key.split('/')[0],episode=key,method=m,category=r['category'],candidates=r['count'],instances=r['instances'],
            candidate_sha256=r['digest'],success=r['success'],spl=r['spl'] if eligible else None,length_m=length,steps=len(a),
            reason=r['reason'],old_shared_hit=oh,old_shared_spl=ot if eligible else None,old_shared_m=om,
            independent_hit=ih,independent_spl=it if eligible else None,independent_m=im,
            ours_hit=ph,ours_spl=pt if eligible else None,ours_m=pm,views=ev['view_switch'],recover=ev['recover'],
            alternatives=ev['replace_stand'],backend_calls=r['backend_calls'],skeleton_plans=r['skeleton_plans'])
    rows=[]
    cache=ROOT/'validated-rows'/hashlib.sha256(Path(__file__).read_bytes()+spec['run_sha256'].encode()).hexdigest()
    with ThreadPoolExecutor(52) as ex:
        for d,task in spec['tasks'].items():
            for m in spec['methods']:
                for scene,ids in task['full'].items():
                    path=cache/m/d/(scene+'.json.gz')
                    keys=[scene+'/'+i for i in ids]
                    if path.exists():
                        with gzip.open(path) as f:group=json.load(f)
                        assert [r['episode'] for r in group]==keys and all(r['dataset']==d and r['method']==m for r in group)
                    else:
                        if precheck and {p.name[:-8] for p in (ROOT/'runs'/m/d/scene).glob('*.json.gz')}!=set(ids):continue
                        group=list(ex.map(one,[(d,k,m) for k in keys]))
                        path.parent.mkdir(parents=True,exist_ok=True)
                        tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
                        tmp.write_bytes(gzip.compress(json.dumps(group,allow_nan=False).encode(),2));tmp.replace(path)
                    rows.extend(group)
    if precheck:
        print('Validated closed-loop episodes:',len(rows),flush=True)
        return
    assert len(rows)==len(primary)*len(spec['methods'])
    write_csv(OUT/'full-paired.csv',rows)
    def agg(group):
        def avg(field):
            v=[r[field] for r in group if r[field] is not None]
            return statistics.mean(v) if v else None
        def count(field):return sum(int(bool(r[field])) for r in group)
        def gain(b,a):return sum(r[b]==0 and r[a]==1 for r in group)
        return dict(n=len(group),hit=count('success'),sr=avg('success'),spl=avg('spl'),spl_n=sum(r['spl'] is not None for r in group),
            independent_sr=avg('independent_hit'),independent_spl=avg('independent_spl'),old_shared_sr=avg('old_shared_hit'),
            old_shared_spl=avg('old_shared_spl'),old_gains=gain('old_shared_hit','success') if group[0]['old_shared_hit'] is not None else None,
            old_losses=gain('success','old_shared_hit') if group[0]['old_shared_hit'] is not None else None,
            new_only_vs_ours=gain('ours_hit','success'),ours_only_vs_new=gain('success','ours_hit'),ours_sr=avg('ours_hit'),ours_spl=avg('ours_spl'),
            switched=count('views'),recovered=count('recover'),alternate=count('alternatives'),
            no_planning_call=sum(r['backend_calls']==0 for r in group))
    datasets=defaultdict(list);scenes=defaultdict(list)
    for r in rows:
        datasets[r['dataset'],r['method']].append(r);scenes[r['dataset'],r['scene'],r['method']].append(r)
    sums=[dict(dataset=d,method=m,**agg(g)) for (d,m),g in datasets.items()]
    for r in sums:
        d=r['dataset'];assert (r['n'],r['spl_n'])==({'mp3d':(2195,2195),'hssd':(1248,1217)}[d])
        group=datasets[d,r['method']]
        common=[x for x in group if x['success'] and x['ours_hit']]
        r['shared_success_n']=len(common)
        r['paired_length_m']=statistics.mean(x['length_m']-x['ours_m'] for x in common) if common else None
        by_building=defaultdict(list)
        for x in group:by_building[x['scene']].append(x)
        totals=[]
        for g in by_building.values():
            valid=[x for x in g if x['spl'] is not None]
            totals.append((sum(x['success']-x['ours_hit'] for x in g),len(g),
                           sum(x['spl']-x['ours_spl'] for x in valid),len(valid),
                           sum(x['success']-x['old_shared_hit'] for x in g if x['old_shared_hit'] is not None),
                           sum(x['spl']-x['old_shared_spl'] for x in valid if x['old_shared_spl'] is not None)))
        rng=random.Random(821);srs=[];spls=[];upgrade_srs=[];upgrade_spls=[]
        for _ in range(4000):
            draw=rng.choices(totals,k=len(totals));a,b,c,e,u,v=map(sum,zip(*draw))
            srs.append(a/b)
            if e:spls.append(c/e)
            if r['old_shared_sr'] is not None:
                upgrade_srs.append(u/b)
                if e:upgrade_spls.append(v/e)
        for var,values in [('sr',srs),('spl',spls),('upgrade_sr',upgrade_srs),('upgrade_spl',upgrade_spls)]:
            values.sort()
            r[var+'_delta_ci025']=values[int(.025*(len(values)-1))] if values else None
            r[var+'_delta_ci975']=values[int(.975*(len(values)-1))] if values else None
    write_csv(OUT/'summary.csv',sums)
    write_csv(OUT/'scenes.csv',[dict(dataset=d,scene=s,method=m,**agg(g)) for (d,s,m),g in scenes.items()])
    def cell(a,b):return '—' if a is None else f'{a*100:.2f}% / {b:.4f}'
    lines=['# 完整双图模块的迁移对照','','原评分以全部冻结任务计算 SR。HSSD 的 SPL 覆盖 1,217 个有效任务，MP3D 覆盖 2,195 个。每次重新执行均保留动作与实际位姿。']
    for d in ['hssd','mp3d']:
        g=[r for r in sums if r['dataset']==d];ref=g[0]
        lines+=['',f"## {d.upper()}",'',f"本文主结果为 {cell(ref['ours_sr'],ref['ours_spl'])}。",'',
                '| 方法 | 独立适配 SR / SPL | 共享旧版 SR / SPL | 加入完整版 SR / SPL | 新版成功数 | 相对旧版挽回 / 丢失 |','|---|---|---|---|---:|---|']
        for r in g:
            changes='—' if r['old_gains'] is None else f"{r['old_gains']} / {r['old_losses']}"
            lines.append(f"| {LABEL[r['method']]} | {cell(r['independent_sr'],r['independent_spl'])} | {cell(r['old_shared_sr'],r['old_shared_spl'])} | {cell(r['sr'],r['spl'])} | {r['hit']}/{r['n']} | {changes} |")
    lines+=['','独立适配自行生成候选与决定停车。旧共享版与新共享版使用逐任务哈希一致的多高度停靠点。新版加入冻结的可观察性重选、偏航后的停车复核与停滞恢复。Snap 属于附加几何对照，缺少同协议旧共享结果。HOV-SG 提供骨架规划，恢复阶段共用精确跟踪器。其余方法保留各自的站位打分、提议或投影。MP3D 与 HSSD 使用同一版参数。','',
            '逐任务表记录官方评分、路径长度、站位重选和恢复触发。这里的独立到完整版差值包含多个模块；旧共享到新共享的差值量化新增可观察性和恢复的联合效果。两个数据集的验证集均已用于开发。']
    (OUT/'实验结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    source_files=[ROOT/'protocol.json',ROOT/'worker.py',ROOT/'worker-at-freeze.py',ROOT/'harness-audit.json',ROOT/'transfer.py',ROOT/'report.py',
                  E/'independent-category-nav-v1/results/episodes.csv',E/'independent-mapg-bim-hov-v1/results/episodes.csv',
                  E/'category-all-standpoints-v1/results/full-episodes.csv',E/'instance-observability-v1/results/full-paired.csv',
                  E/'instance-observability-v1/station_policy.py',E/'instance-observability-v1/observability.py']
    evidence=dict(protocol=spec['run_sha256'],verified_trajectories=len(rows),
                  original_scores='Habitat STOP and VIEW_POINTS; strict <0.1m; 500 actions',
                  sha256={str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files})
    (OUT/'evidence.json').write_text(json.dumps(evidence,indent=2))
    print('SCORED',len(rows),flush=True)
if __name__=='__main__':main()
