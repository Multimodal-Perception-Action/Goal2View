"""Write the Chinese readout only when the seven methods have matched native results."""
import csv,json,math,statistics
from collections import Counter
from pathlib import Path
D=Path(__file__).resolve().parent;O=D/'paired-release';A=D/'aligned-v2'
def read(file):
    with (O/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def pct(x):return f'{100*float(x):.2f}%'
def report():
    audit=json.loads((O/'audit.json').read_bytes());assert audit['full_complete']
    rows=[r for r in read('summary.csv') if r['split']=='full']
    pair=[r for r in read('paired.csv') if r['scene']=='ALL'];by={r['method']:r for r in rows}
    parser=json.loads((D/'frozen/freeze.json').read_bytes())
    geom=json.loads((A/'results/view-registration.json').read_bytes());manifests=[json.loads((A/'frames'/r['scene']/'manifest.json').read_bytes()) for r in geom]
    valid=sum(f['depth_consistent'] for m in manifests for f in m['frames']);total=sum(f['valid_depth'] for m in manifests for f in m['frames'])
    match=sum(r['near_assigned_geometry'] for r in geom);pts=sum(r['registered_samples'] for r in geom)
    text=['# Matterport3D ObjectNav 全量验证','',
          '沿用 HSSD 上的双图选点和停车规则，在 Habitat 官方发布的 MP3D ObjectNav v1 验证集上评测。验证集含 11 个真实扫描场景、21 个目标类别、2,195 个起点与类别目标。所有方法逐条完成，保留 15,365 条轨迹。MP3D 场景此前用于其他导航任务，本表检验 HSSD 到 MP3D ObjectNav 的迁移。','',
          '| 方法 | 任务输入 | 成功数 / 2,195 | SR | SPL |','|---|---|---:|---:|---:|']
    for r in rows:
        info='完整场景实例、网格、相同的可见终点与停车确认' if r['method'] in ['dual','hovsg-matched','habitat-detour'] else '16 个固定视图、通行网格'
        text.append(f"| {r['name']} | {info} | {r['hits']} | {pct(r['sr'])} | {float(r['spl']):.4f} |")
    text+=['','## 同一任务的得失','','下表中的差值均为双图减去对照。两组各自独有的成功数，揭示净差后面的任务交换。','',
           '| 对照 | 两者都成功 | 仅双图成功 | 仅对照成功 | 都未成功 | SPL 差 |','|---|---:|---:|---:|---:|---:|']
    for r in pair:
        text.append(f"| {by[r['method']]['name']} | {r['both']} | {r['dual_only']} | {r['other_only']} | {r['neither']} | {float(r['delta_spl']):+.4f} |")
    text+=['','## 如何解释这组实验','',
    '- 双图用已知实例 Mesh 构建语义停靠区，以通行图和可见性筛选终点。HOV-SG 使用作者的 Voronoi 骨架组件，Habitat/Detour 使用原生多目标路径搜索。三者共享完整实例、候选生成、可见性证据、停车规则和控制器。这两行最适合检验规划选择带来的差异。',
    '- VLMaps 基于 LSeg 稠密视觉特征。ConceptGraphs 用视觉与三维重叠融合物体。OVSG 用作者的 NotionGraph 查询视觉实例。Clio-batch 用冻结的类别词表聚类并导出物体。四组使用同样的 4 个相机位置、每处 4 个朝向和已有通行网格，后三组额外使用匿名实例掩码。视图覆盖与类别识别均会影响 SR。上述五篇工作均按本项目接口适配，第六个外部对照是 Habitat 原生规划器。',
    '- 此评测输入为对象类别，目标可以是任一合格实例。它检验寻找并靠近对象的导航能力。开放式空间描述、双物体关系、紧内存压缩和动态重规划各需要自己的实验。',
    '- 固定 Habitat-Sim 0.2.5 与 MP3D 原配置，单步前进、转向和 STOP 在模拟器执行。最多 500 步，主动停车且到官方合格视点的测地距离小于 0.1 m 记成功。SPL 对成功任务按实际路径长度加权。官方视点仅进入评分器。',
    f'- 实例注册保留与原深度相差不超过 7.5 厘米的首个标注三角面。176 帧有有效深度的像素中，{pct(valid/total)} 通过深度检查；其余保持未知。按已观察目标实例抽样，{match:,}/{pts:,} 个三维点落在对应实例容差内。此项检验几何对齐。16 个视图每场景实际观察到 {min(len(r["observed_category_pixels"]) for r in geom)} 至 {max(len(r["observed_category_pixels"]) for r in geom)} 个评测类别。',
    '- 各方法用 12 个冻结任务逐步核对加速前后的动作、位姿、终点距离、SR 与 SPL，全量按原任务键计分。完整 Mesh 与稀疏视图两组拥有不同的先验信息，跨组得分反映整体系统表现。','',
    '官方资料可查看 [Habitat 数据目录](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md) 和 [MP3D ObjectNav 配置](https://github.com/facebookresearch/habitat-lab/blob/v0.2.5/habitat-lab/habitat/config/benchmark/nav/objectnav/objectnav_mp3d.yaml)。','',
    '同目录下的 summary.csv 是汇总分数，episodes.csv 为逐任务结果，per-scene.csv 与 paired.csv 给出逐场景对照。']
    source=D.parent/'matched-hov-stopwatch-v1/results/full/methods.csv'
    with source.open(encoding='utf-8-sig') as f:hssd={r['method']:r for r in csv.DictReader(f)}
    text+=['','## 相同规则下的两个数据集','',
        '| 方法 | HSSD 成功数 | HSSD SR | HSSD SPL | MP3D 成功数 | MP3D SR | MP3D SPL |','|---|---:|---:|---:|---:|---:|---:|']
    for m,key in [('dual','grid_both'),('hovsg-matched','skeleton_both')]:
        h=hssd[key];r=by[m]
        text.append(f"| {r['name']} | {h['success']}/{h['n']} | {pct(h['sr'])} | {float(h['spl']):.4f} | {r['hits']}/{r['expected']} | {pct(r['sr'])} | {float(r['spl']):.4f} |")
    text+=['','HSSD 的 SR 使用 1,248 条任务，SPL 使用共同有定义的 1,217 条。MP3D 两个指标均使用 2,195 条。两个数据集的场景、类别和起点分布各异，跨数据集分差同时包含这些任务难度差异。']
    (O/'MP3D-ObjectNav-实验结果.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
if __name__=='__main__':report()

