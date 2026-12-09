"""Render the finished paired readout without rounding before comparisons."""
import json
from common import HERE
dest=HERE/"results"
r=json.loads((dest/"comparison.json").read_text())
labels={"dual":"完整标注双图","association_off":"完整标注、关闭预存关联","official":"HSSD 官方发布策略",
        "clio":"Clio-batch 地图适配","vlmaps":"VLMaps 语义地图适配","conceptgraphs":"ConceptGraphs 对象融合与检索",
        "ovsg":"OVSG 单类别实例检索","hovsg":"HOV-SG 通行骨架适配"}
new=["vlmaps","conceptgraphs","ovsg","hovsg"]
lines=["# HSSD 四个新增外部方法的全量对照","",
    f"106 上的实验覆盖 {r['scenes']} 个场景、{r['n']:,} 条原始 ObjectNav 验证任务。四种新增方法分别在 Habitat 中实际执行动作。采用原发布配置的 STOP 和 0.1 米成功距离，最多 500 步。逐条重算动作路径长度与有定义的 SPL，并与冻结起点、目标类别及原始测地距离核对。",
    "","| 方法 | 12 条验收成功数 | 全量成功数 | SR | SPL |","|---|---:|---:|---:|---:|"]
for method in [*new,"dual","association_off","official","clio"]:
    if method not in r["results"]:continue
    d=r["results"][method]
    pilot=json.loads((dest/(method+"-pilot.json")).read_text())["hits"] if method in new else "见前轮记录"
    lines.append(f"| {labels[method]} | {pilot} | {d['hits']:,}/{r['n']:,} | {d['SR']:.2%} | {d['SPL']:.4f} |")
lines.extend(["",f"SR 的分母始终是 {r['n']:,}。同一组 {r['nonfinite']} 条任务的初始测地距离非有限，保留原始动作及 SR，原生 SPL 留空。上表 SPL 取共同有定义的 {r['common_spl']:,} 条。","","## 逐任务比较","",
    "| 外部方法 | 与双图均成功 | 仅双图成功 | 仅外部方法成功 | 均未成功 |","|---|---:|---:|---:|---:|"])
for m,v in r["paired_with_dual"].items():
    lines.append(f"| {labels[m]} | {v['both']} | {v['dual_only']} | {v['external_only']} | {v['neither']} |")
v=r["concept_ovsg_pairs"]
if v:
    lines.extend(["",f"ConceptGraphs 与 OVSG 同时成功 {v['concept_1_ovsg_1']} 条，仅 ConceptGraphs 成功 {v['concept_1_ovsg_0']} 条，仅 OVSG 成功 {v['concept_0_ovsg_1']} 条。"])
if "hovsg" in r["results"]:
    h=json.loads((dest/"hovsg-full.json").read_text())
    lines.extend(["",f"HOV-SG 组有 {h['skeleton_used']} 条任务的规划记录包含骨架边，{h['moved']} 条任务发生了实际位移。这两项分别从规划记录和轨迹统计。"])
lines.extend(["","## 结果适用范围","",
    "HOV-SG 骨架和原双图共享完整标注、位姿、通行网格和目标区，主要比较路线表示与接入方式。VLMaps 从固定 RGB-D 中提取稠密特征。ConceptGraphs 使用匿名单帧实例掩码做可见对象关联。OVSG 使用跨帧一致的匿名实例 ID，评估单个类别查询。后三组共用到达规划器，但建图先验有差异。这些结果不能直接归因为双图关联本身。关闭预存关联的实验提供了同一输入下的单独验证。",
    "","同目录的 paired-1248.csv 汇集逐任务八组得分，per-scene.csv 提供逐场景结果。各新增方法的 full.csv 还附带实际移动长度、动作数和停止原因。原始动作和位姿保存在服务器 external-four-v1/runs 下。具体适配和代码版本见上级目录的 PROTOCOL.md。"])
(dest/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
