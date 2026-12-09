"""Verify both frozen complete runs and join the diagnostic audit with their outcomes."""
import csv,json
import random
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
out=root/'results'
def load_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(base):
    r=base/'results';return json.loads((r/'full.json').read_bytes()),{(x['dataset'],x['key']):x for x in load_csv(r/'full-episodes.csv')}
a,ar=read(root);b,br=read(root/'selection-only')
assert ar.keys()==br.keys() and len(ar)==3443
diag={x['key']:x for x in load_csv(out/'diagnosis147.csv')};assert len(diag)==147
rows=[]; detail=[]
for (ds,key),x in ar.items():
    y=br[ds,key]
    for v in ['category','old','old_spl','mapg','mapg_spl','protected','diagnosed']:assert x[v]==y[v]
    for z in (x,y):
        if z['switched']=='False':
            assert z['old']==z['new'] and z['old_spl']==z['new_spl'] or (z['old']==z['new'] and abs(float(z['old_spl'])-float(z['new_spl']))<1e-5)
    t={v:x[v] for v in ['dataset','key','category','old','old_spl','mapg','mapg_spl','old_m','mapg_m','protected','diagnosed']}
    for name,z in [('restricted',x),('selection_only',y)]:
        for v in ['new','new_spl','new_m','new_stop','switched','instance_switched']:t[name+'_'+v]=z[v]
    rows.append(t)
    if ds=='mp3d' and key in diag:detail.append(dict(**diag[key],restricted_success=x['new'],selection_only_success=y['new'],selection_only_switched=y['switched']))
write_csv('all-methods-paired.csv',rows)
write_csv('audit147-final.csv',detail)
li=['# 原双图、几何偏好改版与独立 MAPG 的同任务复测','',
'在 106 上复现了 MP3D 147 对旧轨迹，并核对两种方法每步位置、最终 STOP、SR 和 SPL。下列两版均经同一批小样本，再在原任务全集闭环执行。专项及保护集按旧结果冻结，均属于全量的子集。','',
'| 方法 | HSSD 成功数 / 1,248 | HSSD SR | HSSD SPL | MP3D 成功数 / 2,195 | MP3D SR | MP3D SPL |','|---|---:|---:|---:|---:|---:|---:|']
for source,typ,name in [(a,'mapg','独立 MAPG 类别导航适配'),(a,'old','原双图'),(a,'new','几何偏好，同时限制执行期停靠集合'),(b,'new','几何偏好仅用于选点，恢复原 STOP 集合')]:
    h=source['hssd'][typ];m=source['mp3d'][typ]
    li.append(f"| {name} | {h['hits']} | {h['sr']:.2%} | {h['spl']:.4f} | {m['hits']} | {m['sr']:.2%} | {m['spl']:.4f} |")
li+=['','SR 计入所有任务。SPL 沿用原协议，HSSD 计入初始测地距离为正且有限的 1,217 条，MP3D 为 2,195 条。','',
'## 从失败轨迹定位问题','',
'把 147 条按回放发现的首个可定位差异归类。70 条停在有同类 Mesh 标签却无官方参考视点的实例旁，涉及 25 个实例、8 个建筑，47 条的目标类别为画。62 条在所停实例的候选中有合格站位，原选点未命中。5 条在所停实例的候选中没有合格点。8 条曾走进得分范围后又离开。另 2 条计划点合格，实际停车位置偏出。147 条在同类别、同连通分量的双图候选中都至少存在一个合格点。分类按先后归因，仅说明可观测到的差异。','',
'例如 x8F5xyUWy9e/86，两组选择同一件 65 号座椅。原双图的 79 个站位中有 30 个落入评分范围，实际停车距参考点 1.271 m；MAPG 为 0.056 m。','',
'## 修改与检查','',
'首次计划若从薄物体侧面掠视，或停在大物体远端，才寻找更正面或靠中心的可见站位。额外计划路程最多 0.60 m，短路上的上限更低。候选构造、控制器及官方评分均沿用原版。几何阈值在小样本运行前冻结，所有线上判断只用 Mesh、NavMesh 及本机位姿。','',
'第一版把低偏好的格子加入执行期排除集合。MP3D 新增 15 条失败全部选中原实例后超时，涉及桌子 12 条和床 3 条。为区分选点与停车阶段的影响，补跑了仅在规划时使用偏好的对照，选完立即恢复此前可停车的集合。该对照是在发现上述执行问题后追加的，保持了第一版阈值。','',
'| 版本 | 数据集 | 新增成功 | 新增失败 | 共同成功的旧路程 → 新路程 | 147 条中追回 | 172 条中保住 |','|---|---|---:|---:|---:|---:|---:|']
for source,label in [(a,'限制执行集合'),(b,'仅改选点')]:
    for ds in ('hssd','mp3d'):
        s=source[ds];mp=ds=='mp3d'
        li.append(f"| {label} | {ds.upper()} | {s['won']} | {s['lost']} | {s['joint_old_m']:.3f} → {s['joint_new_m']:.3f} m | {s['rescued_147'] if mp else '—'} | {s['protected_172'] if mp else '—'} |")
li+=['','MP3D 第一版新增的 15 条超时，在恢复原停车集合后全部重新成功。仅改选点版新增的 4 条失败为另外 2 条沙发和 2 条柜台任务，都发出了可见性确认的 STOP。']
bands={}
for ds in ('hssd','mp3d'):
    groups={}
    for (dataset,key),x in br.items():
        if dataset!=ds:continue
        g=groups.setdefault(key.split('/')[0],[0,0,0,0.])
        g[0]+=1;g[1]+=int(x['new'])-int(x['old'])
        if x['old_spl']:
            g[2]+=1;g[3]+=float(x['new_spl'])-float(x['old_spl'])
    vals=list(groups.values());rng=random.Random(147);sr=[];spl=[]
    for _ in range(10000):
        sample=rng.choices(vals,k=len(vals))
        ns,win,nv,dspl=map(sum,zip(*sample))
        sr.append(100*win/ns);spl.append(dspl/nv)
    sr.sort();spl.sort()
    bands[ds]=dict(buildings=len(vals),SR_percentage_points=[sr[249],sr[9749]],SPL=[spl[249],spl[9749]])
    li+=['',f"{ds.upper()} 按建筑进行配对 bootstrap（{len(vals)} 个建筑，10,000 次）。仅改选点相对原版的差值 95% 区间为 SR [{sr[249]:+.3f}, {sr[9749]:+.3f}] 个百分点，SPL [{spl[249]:+.5f}, {spl[9749]:+.5f}]。区间描述当前样本的建筑间变异。"]
(out/'paired-intervals.json').write_text(json.dumps(bands,indent=2))
li+=['','| 原专项归因 | 条数 | 第一版追回 | 仅改选点追回 |','|---|---:|---:|---:|']
for reason,title in [('instance_without_official_view','所选实例无参考视点'),('scoring_candidate_available_but_not_selected','有合格站位但没选到'),('no_scoring_candidate_for_stop_instance','所选实例的候选无合格点'),('passed_scoring_pose_ended_outside','进入范围后离开'),('planned_point_scores_executed_stop_misses','原计划合格，实际停车偏出')]:
    z=[x for x in detail if x['attribution']==reason]
    li.append(f"| {title} | {len(z)} | {sum(int(x['restricted_success']) for x in z)} | {sum(int(x['selection_only_success']) for x in z)} |")
li+=['','逐条诊断及两版结果见 audit147-final.csv，3,443 条配对结果见 all-methods-paired.csv。原轨迹、第一版、仅改选点版分别保存，复测数据包含用于失分诊断的场景。']
(out/'最终对照.md').write_text('\n'.join(li)+'\n',encoding='utf8')
