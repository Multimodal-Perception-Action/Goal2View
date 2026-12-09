"""Release only verified full-cohort metrics and per-task paired comparisons."""
import csv,json,hashlib,math,os,tarfile,statistics,time
from collections import Counter
from layout import *
from coverage import collect as coverage, save,OUT
VIS=['vlmaps','conceptgraphs','ovsg','clio'];NEW=VIS+['dual']
NAMES={'vlmaps':'VLMaps','conceptgraphs':'ConceptGraphs','ovsg':'OVSG','clio':'Clio-batch','dual':'双图＋OVSG 观测地图'}
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def count_done():
    counts={}
    for m in NEW:
        n=0
        for s,ii in F['full'].items():
            p=WORK/'runs'/m/s
            if p.exists():n+=sum(e.name.endswith('.json') for e in os.scandir(p))
        counts[m]=n
    return counts
def pct(x):return f'{100*x:.2f}%'
def score():
    cov=coverage();old=rows(PREVIOUS/'paired-release/episodes.csv')
    older={m:{} for m in ['dual','hovsg-matched','habitat-detour']+VIS}
    keys={(s,i) for s,ii in F['full'].items() for i in ii}
    assert len(keys)==2195
    for r in old:
        k=r['scene'],r['episode'];older[r['method']][k]=(int(r['success']),float(r['spl']),r['category'])
    assert all(set(rr)==keys for rr in older.values())
    data={m:{} for m in NEW};summ=[];changes=[];flat=[]
    for m in NEW:
        for s,ids in F['full'].items():
            for i in ids:
                k=s,i;r=json.loads((WORK/'runs'/m/s/(i+'.json')).read_bytes())
                ref_root=PREVIOUS/'runs' if m in ['dual','vlmaps'] else PREVIOUS/'aligned-v2/runs'
                ref=json.loads((ref_root/m/s/(i+'.json')).read_bytes())
                assert r['key']==ref['key']==s+'/'+i and r['initial']==ref['initial'] and r['positions'][0]==ref['positions'][0]
                assert r['goal']==ref['goal']==older[m][k][2]
                actions=r['actions'];pos=r['positions']
                assert 1<=len(actions)<=500 and len(actions)+1==len(pos) and r['success']==int(actions[-1]=='stop' and r['final'] is not None and r['final']<.1)
                length=sum(math.dist(a,b) for a,b in zip(pos,pos[1:]))
                assert abs(length-r['length_m'])<.001
                spl=r['spl'];assert spl is not None and 0<=spl<=1.00001
                if r['initial']>0:assert abs(spl-r['success']*r['initial']/max(r['initial'],length))<1e-4
                data[m][k]=(r['success'],spl,r['goal'])
                flat.append(dict(method=m,scene=s,episode=i,category=r['goal'],hits=r['success'],spl=spl,steps=r['steps'],distance_m=r['length_m'],stop=r['stop']))
        assert set(data[m])==keys
    def summary(m,condition,vals):
        n=len(vals);h=sum(a[0] for a in vals.values());v=sum(a[1] for a in vals.values())/n
        return dict(method=m,condition=condition,n=n,hits=h,sr=h/n,spl=v)
    for m in VIS:
        summ.extend([summary(m,'sparse16',older[m]),summary(m,'dense',data[m])])
    summ.append(summary('dual','same_ovsg_observations',data['dual']))
    for m in ['dual','hovsg-matched','habitat-detour']:summ.append(summary(m,'annotated_mesh',older[m]))
    def paired(m,kind,a,b):
        for scene in ['ALL']+list(F['full']):
            kk=keys if scene=='ALL' else {(scene,i) for i in F['full'][scene]}
            c=Counter((a[k][0],b[k][0]) for k in kk)
            changes.append(dict(method=m,comparison=kind,scene=scene,n=len(kk),new_only=c[1,0],other_only=c[0,1],both=c[1,1],neither=c[0,0],
                delta_spl=sum(a[k][1]-b[k][1] for k in kk)/len(kk)))
    for m in VIS:paired(m,'dense-minus-sparse',data[m],older[m])
    paired('dual','same-input-dual-minus-ovsg',data['dual'],data['ovsg'])
    for m in VIS:paired(m,'annotated-dual-minus-dense-visual',older['dual'],data[m])
    save('metrics.csv',summ);save('paired.csv',changes);save('episodes.csv',flat)
    def total(field):return sum(r[field] for r in cov)
    by={(r['method'],r['condition']):r for r in summ}
    lines=['# MP3D 同源 Mesh 全场景 RGB-D 对照','',
     'Habitat ObjectNav v1 官方验证集含 11 个真实扫描场景、21 个目标类别和 2,195 条任务。在原场景、起点、类别、动作和官方评分规则下，每种视觉地图重新运行全部任务；双图另以相同 OVSG 观测地图独立运行。','',
     '## 稀疏与稠密采集的成对比较','',
     '| 方法 | 16 帧成功数 | 全场景成功数 | 16 帧 SR | 全场景 SR | 16 帧 SPL | 全场景 SPL | 新增 / 丢失成功 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in VIS:
        a,b=by[m,'sparse16'],by[m,'dense'];p=next(r for r in changes if r['method']==m and r['comparison']=='dense-minus-sparse' and r['scene']=='ALL')
        lines.append(f"| {NAMES[m]} | {a['hits']} | {b['hits']} | {pct(a['sr'])} | {pct(b['sr'])} | {a['spl']:.4f} | {b['spl']:.4f} | {p['new_only']} / {p['other_only']} |")
    lines+=['','## 双图的比较条件','',
      '| 输入和算法 | 成功数 / 2,195 | SR | SPL |','|---|---:|---:|---:|']
    for m,condition,label in [('dual','annotated_mesh','完整标注 Mesh · 双图'),('hovsg-matched','annotated_mesh','完整标注 Mesh · HOV-SG 骨架'),('habitat-detour','annotated_mesh','完整标注 Mesh · Habitat/Detour'),('ovsg','dense','稠密观测 · OVSG 地图与原停靠规则'),('dual','same_ovsg_observations','相同 OVSG 地图 · 双图的可见终点与停车确认')]:
        r=by[m,condition];lines.append(f"| {label} | {r['hits']} | {pct(r['sr'])} | {r['spl']:.4f} |")
    p=next(r for r in changes if r['comparison']=='same-input-dual-minus-ovsg' and r['scene']=='ALL')
    lines+=['',f"两组共用同一份 OVSG 预测区域、通行网格与控制器。双图额外从同一批深度图重建 4 厘米 TSDF 表面核验可见性；到达成功仅双图为 {p['new_only']} 条，仅 OVSG 为 {p['other_only']} 条。配对结果反映增加观测几何、选点和停车确认这一整套处理的净效果。",
        '','## 覆盖核验','',
        f"保留旧 176 帧并补采到 {total('frames'):,} 帧。每场景 {min(r['frames'] for r in cov)}–{max(r['frames'] for r in cov)} 帧，所有 {total('reference_cells'):,} 个导航网格参考样点在同一连通岛、同高度附近、无遮挡且距离不超过 2.25 米的相机位置覆盖内。",
        f"在独立视点核验中，稀疏与稠密采集分别覆盖 {pct(total('sparse_surface_hits')/total('audit_surface_cells'))} 与 {pct(total('dense_surface_hits')/total('audit_surface_cells'))} 的参考表面。核验将深度点量化为 20 厘米体素，容差为 25 厘米；分母是独立相机真正看到的表面。",
        f"21 个任务类别在这 11 个场景中共有 {total('all_goal_instances'):,} 个已标注、有有效几何的实例。用至少一帧中有 64 个深度注册像素为可见标准，稀疏采集覆盖 {total('sparse_observed_instances')} 个，稠密采集覆盖 {total('dense_observed_instances')} 个。这是采集覆盖率，视觉模型还需要识别并选对实例。",'',
        '## 实验边界','',
        '- 所有拍摄位置由 NavMesh 和几何遮挡确定。额外视角为四个水平方向分别俯仰 23°。建图使用冻结词表；起点、官方合格视点与任务结果不参与选帧。测试时要求 STOP 且距官方视点的测地距离小于 0.1 米，最多 500 步。',
        '- VLMaps 读取同一批 RGB-D 与位姿。Clio、ConceptGraphs、OVSG 接收同源 RGB-D 和匿名实例掩码。掩码由标注三角面投影并与实测渲染深度比对，7.5 厘米以外的像素保留未知；类别通过各方法的视觉前端推断。公开组件沿用上一轮适配、模型与查询规则。',
        '- 完整标注 Mesh 组拥有实例类别与遮挡背后的几何。此组沿用已核验的全量参考。改变视觉覆盖、改变信息先验和改变终点规则分别有对应的对照。公开任务目标是类别，复杂语言关系需要另作评测。',
        '- 独立视点按场景标注的典型房间地面高度分层。视点覆盖和体素接近度都无法证明拍到了每个物体的全部表面。数据目录及评分见 [Habitat 官方](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md)。']
    (OUT/'MP3D-全场景覆盖对照.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    audit=dict(frozen_sha256=hashlib.sha256((PREVIOUS/'frozen/freeze.json').read_bytes()).hexdigest(),official_episodes=len(keys),new_trajectories=len(flat),reference_results='previous seven-method verified full release',complete=True)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    names=['metrics.csv','paired.csv','episodes.csv','coverage.csv','coverage-by-floor.csv','inputs.csv','audit.json','MP3D-全场景覆盖对照.md']
    tmp=OUT/'dense-results.tar.gz.tmp'
    with tarfile.open(tmp,'w:gz') as a:
        for name in names:a.add(OUT/name,arcname=name)
    tmp.replace(OUT/'dense-results.tar.gz');print('COMPLETE',audit,flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    while True:
        count=count_done();maps={m:sum((WORK/'maps'/m/(s+'.json')).is_file() for s in SCENES) if m!='clio' else sum((WORK/'clio-out'/s/'result.json').is_file() for s in SCENES) for m in VIS}
        tmp=OUT/'progress.tmp';tmp.write_text(json.dumps(dict(maps=maps,episodes=count)));tmp.replace(OUT/'progress.json')
        if all(n==2195 for n in count.values()) and all(json.loads((WORK/'frames'/s/'coverage.json').read_bytes()).get('height_source')=='region floor medians' for s in SCENES):break
        time.sleep(20)
    score()

