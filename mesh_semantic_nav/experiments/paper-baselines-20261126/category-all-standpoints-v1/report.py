"""Aggregate the two independent lanes, check pairing and rederive official metrics."""
import concurrent.futures as cf
import csv
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
METHODS={'mapg':'MAPG','ok_robot':'OK-Robot','bim':'BIM 巡检视点（重实现）',
         'mt_eqa_224':'MT-EQA（224²）','partnr_shared':'PARTNR（逐实例提议）',
         'ours':'本文完整双图'}
DATA=('hssd','mp3d')


def load(path):
    with gzip.open(path) as file:
        return json.load(file)


def csvfile(path,rows):
    with path.open('w',newline='',encoding='utf-8') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def one(job):
    d,key=job
    fname=key+'.json.gz'
    a,b=(load(HERE/l/'episodes'/d/fname) for l in ('fast','view'))
    for attr in ('key','category','start','initial','candidates','instances','digest'):
        assert a[attr]==b[attr],(key,attr)
    tracks=dict(a['methods'],**b['methods'])
    assert a['key']==key and set(tracks)==set(METHODS)
    results=[]
    for name,r in tracks.items():
        steps,xyz=r['actions'],r['positions']
        assert len(steps)+1==len(xyz) and 1<=len(steps)<=500
        assert r['success']==int(steps[-1]==0 and r['final'] is not None and r['final']<.1)
        length=sum(math.dist(u,v) for u,v in zip(xyz,xyz[1:]))
        assert abs(length-r['length_m'])<.0001
        valid=a['initial'] is not None and a['initial']>0
        if valid:
            assert abs(r['spl']-r['success']*a['initial']/max(a['initial'],length))<.0001
        plans=r['plans']
        results.append(dict(dataset=d,scene=key.split('/')[0],episode=key,category=a['category'],method=name,
                      candidates=a['candidates'],instances=a['instances'],candidate_sha256=a['digest'],
                      success=r['success'],spl=r['spl'] if valid else None,length_m=length,steps=len(steps),
                      plans=len(plans),first_instance=plans[0]['object_id'] if plans else None,
                      last_instance=plans[-1]['object_id'] if plans else None,reason=r['reason']))
    return results


def boot(groups):
    rng=random.Random(20261128)
    sr,spl=[],[]
    for _ in range(10000):
        sample=rng.choices(groups,k=len(groups))
        won,n,delta,k=map(sum,zip(*sample))
        sr.append(won/n)
        if k:spl.append(delta/k)
    intervals=[]
    for vals in (sr,spl):
        vals.sort()
        intervals.extend([vals[int(.025*len(vals))],vals[int(.975*len(vals))]])
    return intervals


def mean(vals):
    vs=list(vals)
    return statistics.mean(vs) if vs else None


def report(phase):
    for lane in ('fast','view'):
        assert (HERE/lane/(phase+'-passed.json')).exists()
    dest=HERE/'results'
    dest.mkdir(exist_ok=True)
    rows=[]
    for d in DATA:
        m=json.loads((HERE.parent/'known-mesh-external-v1'/('freeze-'+d+'.json')).read_bytes())
        keys=[s+'/'+i for s,ids in m[phase].items() for i in ids]
        assert len(set(keys))==len(keys)
        with cf.ThreadPoolExecutor(max_workers=14) as ex:
            for result in ex.map(one,((d,k) for k in keys)):
                rows.extend(result)
    summary=[]
    pairs=[]
    buildings=[]
    trace=[]
    for d in DATA:
        groups={name:{v['episode']:v for v in rows if v['dataset']==d and v['method']==name} for name in METHODS}
        ours=groups['ours']
        for name,episodes in groups.items():
            assert episodes.keys()==ours.keys()
            obs=list(episodes.values())
            success=sum(v['success'] for v in obs)
            summary.append(dict(dataset=d,method=name,n=len(obs),hit=success,sr=success/len(obs),
                   spl=mean(v['spl'] for v in obs if v['spl'] is not None),spl_n=sum(v['spl'] is not None for v in obs),
                   multiple_instances=sum(v['instances']>1 for v in obs),no_recorded_plan=sum(v['plans']==0 for v in obs),
                   mean_candidates=mean(v['candidates'] for v in obs)))
            if name=='ours':continue
            cluster=defaultdict(list)
            for key,x in episodes.items():
                y=ours[key]
                assert x['candidate_sha256']==y['candidate_sha256'] and (x['spl'] is None)==(y['spl'] is None)
                cluster[x['scene']].append((y,x))
            rep=[]; won=lost=0
            for scene,records in cluster.items():
                gain=sum(y['success']>x['success'] for y,x in records)
                loss=sum(x['success']>y['success'] for y,x in records)
                valid=[y['spl']-x['spl'] for y,x in records if x['spl'] is not None]
                rep.append((gain-loss,len(records),sum(valid),len(valid)))
                buildings.append(dict(dataset=d,other=name,scene=scene,n=len(records),ours_only=gain,
                                      other_only=loss,spl_delta=mean(valid)))
                won+=gain;lost+=loss
            common=[k for k in ours if ours[k]['success'] and episodes[k]['success']]
            sl,su,pl,pu=boot(rep)
            pairs.append(dict(dataset=d,other=name,buildings=len(cluster),ours_only=won,other_only=lost,
                   common=len(common),common_ours_m=mean(ours[k]['length_m'] for k in common),
                   common_other_m=mean(episodes[k]['length_m'] for k in common),sr_delta=(won-lost)/len(obs),
                   sr_low=sl,sr_high=su,spl_delta=sum(r[2] for r in rep)/sum(r[3] for r in rep),
                   spl_low=pl,spl_high=pu))
    for n,data in [('episodes',rows),('summary',summary),('paired',pairs),('scenes',buildings)]:
        csvfile(dest/(phase+'-'+n+'.csv'),data)
    by={(v['dataset'],v['method']):v for v in summary}
    lines=['# 全类实例、多高度停靠选点对照','',
        '各方法均使用最高版的双图候选、Detour 路径规划、动作控制器及原停车规则。五种外部方法在这里提供选点模块。','',
        '| 方法 | HSSD 成功数 | HSSD SR | HSSD SPL | MP3D 成功数 | MP3D SR | MP3D SPL |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,label in METHODS.items():
        fields=[label]
        for d in DATA:
            v=by[d,name]
            fields.extend([str(v['hit'])+'/'+str(v['n']),format(v['sr'],'.2%'),format(v['spl'],'.4f')])
        lines.append('| '+' | '.join(fields)+' |')
    lines+=['','HSSD、MP3D 的 SPL 有效分母分别为 '+str(by['hssd','ours']['spl_n'])+' 和 '+str(by['mp3d','ours']['spl_n'])+'。SR 包含全部任务。执行器可在途经另一同类实例的合格站位时提前 STOP。','',
            'PARTNR 对每个实例分别提议，再按可行路程选站位。BIM 按论文重实现。其他方法直接使用跨实例的几何或视觉得分。所有策略能在原控制器触发重规划时重新选择实例。','',
            '配对结果见同目录 paired 表，按建筑重采样得到逐项 95% 区间。逐任务表保留候选哈希、实例数、首末规划实例、实际路程和停车原因。']
    (dest/(phase+'-结果.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(phase,'audited',len(rows),flush=True)


if __name__=='__main__':report(sys.argv[1])
