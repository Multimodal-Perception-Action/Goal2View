import csv,json,statistics
from collections import defaultdict,Counter
from pathlib import Path
r=Path(__file__).resolve().parent;o=r/'results'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
f=json.loads((o/'full.json').read_bytes());sm=json.loads((o/'pilot.json').read_bytes())
rs=read(o/'full-paired.csv')
by={(x['dataset'],x['method'],x['key']):x for x in rs}
assert len(by)==len(rs)==2*(1248+2195)
old={(x['dataset'],x['key']):x['new_stop'] or 'step_limit' for x in read(r.parent/'visible-stop-147-independent-v1/selection-only/results/full-episodes.csv')}
mapg_length={(x['dataset'],x['key']):float(x['mapg_m']) for x in read(r.parent/'visible-stop-147-independent-v1/results/all-methods-paired.csv')}
scenes=defaultdict(list)
for x in rs:scenes[x['dataset'],x['method'],x['key'].split('/')[0]].append(x)
with (o/'buildings.csv').open('w',encoding='utf-8-sig',newline='') as file:
    w=csv.writer(file);w.writerow(['dataset','method','building','tasks','successes','only_new_vs_mapg','only_mapg','net_vs_prev','SPL','prior_SPL','MAPG_SPL'])
    for (ds,m,s),g in sorted(scenes.items()):
        h=lambda k:sum(int(x[k]) for x in g)
        av=lambda k:statistics.mean(float(x[k]) for x in g if x[k])
        w.writerow([ds,m,s,len(g),h('hit'),sum(x['hit']>x['mapg'] for x in g),sum(x['hit']<x['mapg'] for x in g),h('hit')-h('prev'),av('spl'),av('prev_spl'),av('mapg_spl')])
li=['# 同一已知 Mesh 下双图与独立 MAPG 的闭环复测','',
'固定 HSSD 1,248 条、MP3D 2,195 条原任务，完整标注场景与多高度 NavMesh 已知。沿用原 Habitat STOP、VIEW_POINTS、严格小于 0.1 米、500 步上限。SR 计入全部任务；SPL 在 HSSD 计入 1,217 条初始距离有限且为正的任务，MP3D 计入全部。MAPG 为原先独立产生候选、选实例及停车的类别导航适配版。对手数字沿用同一冻结任务的原始逐任务结果。','',
'## 结果','',
'| 版本 | HSSD 成功数 | SR | SPL | MP3D 成功数 | SR | SPL |','|---|---:|---:|---:|---:|---:|']
for k,n in [('mapg','独立 MAPG'),('original','原双图'),('prev','上一轮仅改选点'),('recovery','双图＋停滞恢复'),('views_recovery','双图＋可观察性选点与停滞恢复')]:
    vals=[]
    for ds in ['hssd','mp3d']:
        d=f[ds]['views_recovery']; num,spl=d[k] if k in ['original','prev','mapg'] else (f[ds][k]['hits'],f[ds][k]['spl'])
        vals.extend([str(num),f"{num/d['n']:.2%}",f'{spl:.4f}'])
    li.append('| '+' | '.join([n]+vals)+' |')
li+=['','新增两组均从同一原双图控制器出发。遇到连续 48 步在狭小范围打转或路线跟踪失败时，恢复模块用 Habitat 的最短路跟随器重新接近一个双图停靠点，在实际位姿执行原有的 48 射线可见性复核，有限次换点。可观察性扩展在原候选上模拟 23×19 的语义深度射线图，用目标首个交点像素与画面中央区域的重合度估计站位质量，再用多个站位的分位数衡量同一实例能否稳定观察。仅在原站位观察差且额外测地路程在预先设定的范围内才改选。改选后用相同的近点跟随与复核流程。这一组同时改变了被触发任务的执行路径，不能把二者差值全归为像素打分。','',
'两个版本在看到新结果前冻结。同一套无类别特判的几何规则跨两套数据使用，无测试任务 ID、官方参考位姿或评分输入。每套先跑原来 12 条小样本，再扩全量。已检查逐任务成功、SPL、动作数和评分口径。这两套验证数据过去用于失败诊断，此次属于冻结版本的回归。','']
for ds in ['mp3d','hssd']:
    for k in ['recovery','views_recovery']:
        d=f[ds][k];g=[x for x in rs if x['dataset']==ds and x['method']==k]
        regained=Counter(old[ds,x['key']] for x in g if x['hit']=='1' and x['prev']=='0')
        lost=Counter(x['stop'] for x in g if x['hit']=='0' and x['prev']=='1')
        ci=d['mapg_ci'];b=f"{d['protected_retained']}/{d['protected_n']}" if ds=='mp3d' else '不适用'
        li+= [f"### {ds.upper()} · {k}",'',f"小样本 {sm[ds][k]['hits']}/12。全量相对上一轮双图追回 {d['gain_vs_prev']} 条，新增失分 {d['loss_vs_prev']} 条。与 MAPG 配对，本组独胜 {d['only_new']} 条、MAPG 独胜 {d['only_mapg']} 条。专项 147 条中追回 {d['audited_recovered']} 条，原独胜保护集保住 {b}。" if ds=='mp3d' else f"小样本 {sm[ds][k]['hits']}/12。相对上一轮双图追回 {d['gain_vs_prev']} 条，新增失分 {d['loss_vs_prev']} 条。与 MAPG 配对，本组独胜 {d['only_new']} 条、MAPG 独胜 {d['only_mapg']} 条。",'',
            f"相对 MAPG 的建筑级配对 bootstrap 95% 区间为 SR [{ci[0][0]:+.2f}, {ci[0][1]:+.2f}] 个百分点、SPL [{ci[1][0]:+.4f}, {ci[1][1]:+.4f}]。实际触发停滞或错误恢复 {d['recoveries']} 条，观察质量改选 {d['view_switches']} 条。",
            '',f"追回任务的旧退出状态 {dict(regained)}；新增失败的新退出状态 {dict(lost)}。",'']
li+=['## 完整改版与 MAPG 共同成功的任务','',
     '| 数据集 | 共同成功 | 本文平均实际路程 | MAPG 平均实际路程 | 本文成功数高 / 平 / 低的建筑数 |','|---|---:|---:|---:|---|']
for ds in ['hssd','mp3d']:
    pair=[x for x in rs if x['dataset']==ds and x['method']=='views_recovery' and x['hit']==x['mapg']=='1']
    diffs=[sum(int(i['hit'])-int(i['mapg']) for i in g) for (d,k,s),g in scenes.items() if d==ds and k=='views_recovery']
    li.append(f"| {ds.upper()} | {len(pair)} | {statistics.mean(float(i['length_m']) for i in pair):.2f} m | {statistics.mean(mapg_length[ds,i['key']] for i in pair):.2f} m | {sum(x>0 for x in diffs)} / {diffs.count(0)} / {sum(x<0 for x in diffs)} |")
li+=['','逐任务配对见 full-paired.csv，逐建筑结果见 buildings.csv。逐动作、位置、选点与恢复事件保存在 106 同名实验目录 runs/ 下。']
(o/'实验报告.md').write_text('\n'.join(li)+'\n',encoding='utf8')
