"""Make a paired, episode-auditable readout using only exported scoring files."""
import csv,json,random,statistics as st
from pathlib import Path
from collections import defaultdict,Counter
p=Path(__file__).resolve().parent/'results'
def rows(name):
    with (p/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def dump(name,data):
    with (p/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
allrows=rows('full-episodes');audit=rows('diagnosis147');summary=json.loads((p/'full.json').read_bytes());pilot=json.loads((p/'pilot.json').read_bytes())
separate=defaultdict(list)
for x in allrows:separate[x['dataset'],x['key'].split('/')[0]].append(x)
buildings=[]
for (d,b),g in sorted(separate.items()):
    sr=sum(int(i['new'])-int(i['old']) for i in g)
    t=[float(i['new_spl'])-float(i['old_spl']) for i in g if i['old_spl']]
    buildings.append(dict(dataset=d,building=b,n=len(g),net_hits=sr,spl_sum=sum(t),spl_n=len(t),
                          recovered=sum(i['new']>i['old'] for i in g),lost=sum(i['new']<i['old'] for i in g)))
dump('paired-scenes',buildings)
comparison={x['key']:x for x in allrows if x['dataset']=='mp3d'}
for a in audit:
    x=comparison[a['key']];a.update(new_success=x['new'],new_spl=x['new_spl'],new_switched=x['switched'],new_length_m=x['new_m'])
dump('diagnosis147-paired',audit)
diff=[x for x in allrows if x['new']!=x['old']]
if diff:dump('changed-outcomes',diff)
li=['# 双图可见停车失分诊断与冻结策略复测','',
'本轮在 106 上回放了 MP3D 中 MAPG 独胜、原双图确认可见后停车却失分的 147 条轨迹。用原 Habitat 配置、起点和种子执行动作，核对每步位置及最后的 SR、SPL 和评分距离。原双图独胜的 172 条单独登记。运行目录为 visible-stop-147-independent-v1。','',
'## 逐条回放','',
'两种方法最终所选实例相同 29 条，不同 118 条。每条任务的双图全类别可达候选都至少有一个落入官方得分范围。下表按最先定位到的问题互斥归类。','',
'| 归因 | 条数 | 含义 |','|---|---:|---|',
'| 停靠实例没有官方参考视点 | 70 | 47 条为 picture，10 条为 towel。Mesh 的同类实例与官方参考实例集合存在差异，其中 6 条仍可从附近偶然命中另一实例的参考位置。 |',
'| 有合格候选，原选点落在评分范围外 | 62 | 在该实例的原始候选中至少存在一个合格位置。这 62 条均未沿途进入评分范围。 |',
'| 所停实例有参考视点，其候选均未命中 | 5 | 同类别其他实例仍有合格候选。 |',
'| 沿途已进入评分范围，后来停在范围外 | 8 | 属于停车时机的直接证据。 |',
'| 计划终点能得分，实际停车失分 | 2 | 两条 cabinet 任务计划处约 0.064 m，末端误差使评分距离略超 0.1 m。 |','',
'存在跨类现象。147 条中共 11 条沿途进入过评分范围，其中 8 条归入时机，另 3 条按上表归入其他类别。实例是否有参考视点和候选是否能得分均为执行后的诊断。','',
'## 冻结改动','',
'原版优先选可见且可达的最短路站位。新版只检查首次选中的站位。对薄而直立的物体，根据 Mesh 表面样本的水平主轴判断是否从过于倾斜的角度观察。对大物体，检查站位是否远偏于物体中心且另有可用位置。仅在替代站位满足几何条件且额外计划路程不超过 min(0.60 m, 0.20 m + 0.05 × 原计划路程) 时才改选。控制器、停车射线复核和候选地图沿用原版，实际执行路程仍可能超过这项计划路程差额。策略不读取官方参考点、得分或任务 ID。','',
'换点时，这一版也把较低偏好的格子加入了执行期间的排除集合，改变了可发出 STOP 的位置。单独核验这一影响的对照见 selection-only 和最终对照报告。','',
'## 小样本与全量','',
'小样本为原 HSSD 12 条、MP3D 12 条；MP3D 另加按冻结哈希抽出的失分和保护探针各 12 条，合计 36 条。HSSD 原版 12/12，新版 11/12。MP3D 原版及新版均为 21/36，12 条保护探针均保住。小样本计入冻结全集，每条任务只计一次。','',
'| 数据集 | 方法 | 成功 / 总数 | SR | SPL |','|---|---|---:|---:|---:|']
for d in ('hssd','mp3d'):
    t=summary[d]
    for method,label in [('mapg','独立 MAPG 适配版'),('old','原双图'),('new','新双图')]:
        v=t[method];li.append(f"| {d.upper()} | {label} | {v['hits']}/{t['n']} | {v['sr']:.2%} | {v['spl']:.4f} |")
for d,t in summary.items():
    li+=['',f"{d.upper()} 共有 {t['valid_spl']} 条原始最短路为正且有限，计入 SPL。新版换点 {t['changed']} 条，其中换实例 {t['changed_instance']} 条。相对原版，新追回 {t['won']} 条，新增失分 {t['lost']} 条。共同成功 {t['joint_n']} 条，旧、新版平均实际路程分别为 {t['joint_old_m']:.3f} m 和 {t['joint_new_m']:.3f} m。"]
t=summary['mp3d'];li+=['',f"147 条专项失分中新版追回 {t['rescued_147']} 条。原独胜 172 条保住 {t['protected_172']} 条，丢失 {172-t['protected_172']} 条。",
'','诊断样本是依据旧结果选出的。全量任务包含这些样本，因此这轮成绩属于原任务集上的配对回归，新建筑上的泛化仍需独立验证。','',
'逐条记录见 diagnosis147-paired.csv、full-episodes.csv 和 paired-scenes.csv。106 的 runs/数据集/场景/任务.json.gz 保存逐动作、三维轨迹、所选实例和计划。']
names={'instance_without_official_view':'实例无官方参考视点','scoring_candidate_available_but_not_selected':'有合格站位未选中',
       'no_scoring_candidate_for_stop_instance':'该实例候选没有合格点','passed_scoring_pose_ended_outside':'曾进入范围后离开',
       'planned_point_scores_executed_stop_misses':'计划合格，实际停车偏离'}
li+=['','| 原失分类型 | 受查条数 | 新版追回 |','|---|---:|---:|']
for code,label in names.items():
    part=[a for a in audit if a['attribution']==code]
    li.append(f"| {label} | {len(part)} | {sum(int(a['new_success']) for a in part)} |")
(p/'结果.md').write_text('\n'.join(li)+'\n',encoding='utf8')
