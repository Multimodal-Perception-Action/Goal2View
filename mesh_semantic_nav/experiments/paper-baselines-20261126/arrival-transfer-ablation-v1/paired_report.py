"""Summarize completed paired rollouts without changing the frozen intervention."""
import argparse
import csv
import fcntl
import json
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
DISPLAY={'mapg':'MAPG','ok_robot':'OK-Robot','bim':'BIM inspection','mt_eqa_224':'MT-EQA 224',
         'partnr_shared':'PARTNR','hovsg':'HOV-SG','habitat_snap':'Habitat Snap',
         'neither':'选点关、恢复关','views':'仅开可观察性选点','recovery':'仅开停滞恢复',
         'full_reference':'两项均开（主方法）','height_only':'仅保留起点高度（其余同主方法）'}
def num(value):
    return float(value) if value not in (None,'') else None

def dist(a,b,intervals):
    """a/b entries share (scene,episode), SR denominator and finite SPL mask."""
    assert a.keys()==b.keys()
    blocks=defaultdict(lambda:[0,0,0.,0])
    wins=losses=joint=0
    length=[0.,0.]
    for key,x in a.items():
        y=b[key]
        v=blocks[key[0]]
        wins+=x[0]>y[0];losses+=x[0]<y[0]
        v[0]+=x[0]-y[0];v[1]+=1
        assert (x[1] is None)==(y[1] is None)
        if x[1] is not None:
            v[2]+=x[1]-y[1];v[3]+=1
        if x[0] and y[0]:
            joint+=1;length[0]+=x[2];length[1]+=y[2]
    vals=list(blocks.values())
    def delta(sample):
        return (100*sum(r[0] for r in sample)/sum(r[1] for r in sample),
                sum(r[2] for r in sample)/sum(r[3] for r in sample))
    result=dict(only_a=wins,only_b=losses,joint=joint,
                joint_mean_m=[n/joint for n in length] if joint else None,
                delta_sr_pp=delta(vals)[0],delta_spl=delta(vals)[1])
    if intervals:
        rng=random.Random(20261130)
        sample=[delta(rng.choices(vals,k=len(vals))) for _ in range(10000)]
        for k,name in enumerate(('sr95','spl95')):
            v=sorted(p[k] for p in sample);result[name]=[v[249],v[9749]]
    return result

def report(stage):
    with (OUT/(stage+'-paired.csv')).open() as f:rows=list(csv.DictReader(f))
    with (ROOT.parent/'external-full-dual-transfer-v1/results/full-paired.csv').open(encoding='utf-8-sig') as f:
        old={(r['dataset'],r['scene'],r['episode'].split('/')[-1],r['method']):r for r in csv.DictReader(f)}
    detail={}
    lines=['# DualStance 到达停车策略：外部迁移与内部消融','',
           'SR 按全部任务，SPL 排除参考距离非有限或非正的回合。独立成绩使用冻结旧账本。迁移组与内部组使用同一到达停车条件。','']
    for ds in ['hssd','mp3d']:
        groups=defaultdict(dict);controls=defaultdict(dict)
        for r in rows:
            if r['dataset']!=ds:continue
            k=(r['scene'],r['episode'])
            m=r['method']; assert k not in groups[m]
            groups[m][k]=(int(r['success']),num(r['spl']),float(r['length_m']))
            o=old.get((ds,*k,m))
            if o:
                controls[m][k]=(int(o['independent_hit']),num(o['independent_spl']),float(o['independent_m']))
        def scores(g):
            return 100*statistics.mean(i[0] for i in g.values()),statistics.mean(i[1] for i in g.values() if i[1] is not None)
        lines.extend(['## '+ds.upper(),'','|方法|独立 SR (%)|接入 SR (%)|独立 SPL|接入 SPL|新增成功 / 丢失|',
                      '|---|---:|---:|---:|---:|---:|'])
        detail[ds]={}
        for m,g in controls.items():
            d=dist(groups[m],g,stage=='full')
            detail[ds][m+'_vs_independent']=d
            a,b=scores(g),scores(groups[m])
            lines.append(f"|{DISPLAY[m]}|{a[0]:.2f}|{b[0]:.2f}|{a[1]:.4f}|{b[1]:.4f}|{d['only_a']} / {d['only_b']}|")
        lines.extend(['','|内部设置|SR (%)|SPL|主方法独胜 / 此组独胜|','|---|---:|---:|---:|'])
        for m in ['neither','views','recovery','full_reference','height_only']:
            g=groups[m];a=scores(g)
            d=dist(groups['full_reference'],g,stage=='full')
            detail[ds]['full_vs_'+m]=d
            lines.append(f"|{DISPLAY[m]}|{a[0]:.2f}|{a[1]:.4f}|{d['only_a']} / {d['only_b']}|")
        for a,b in [('views','neither'),('recovery','neither')]:
            detail[ds][a+'_vs_'+b]=dist(groups[a],groups[b],stage=='full')
        lines.append('')
    (OUT/(stage+'-paired-effects.json')).write_text(json.dumps(detail,indent=1),encoding='utf-8')
    (OUT/(stage+'-report.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    for stage in ('pilot','full'):
        while not (ROOT/(stage+'.done')).exists():
            if not args.follow:break
            with (ROOT/'campaign.lock').open('a+') as f:
                try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except (BlockingIOError,PermissionError):pass
                else:
                    if not (ROOT/(stage+'.done')).exists():
                        raise RuntimeError('Campaign is no longer running; see campaign.log.')
            time.sleep(15)
        if (ROOT/(stage+'.done')).exists():report(stage)

