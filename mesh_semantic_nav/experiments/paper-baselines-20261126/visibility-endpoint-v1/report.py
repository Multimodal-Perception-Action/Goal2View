"""Build the experiment report from fully scored paired result tables only."""
import json
from pathlib import Path
import csv
OUT=Path(__file__).resolve().parent;RES=OUT/"results"
names={"original":"原版","select":"只改选点","stop":"只改停车","both":"两项都改"}
def main():
    docs=["# 已知 Mesh 下的可见终点与停车对照","",
        "使用相同实例标注、Habitat 通行面、位姿、多源 Dijkstra、离散行走控制器以及 HSSD 原版评分。评分器在机器人发出 STOP 时计算到最近官方目标视点的测地距离，严格小于 0.1 米记为到达。动作上限为 500 步。策略只使用公开 Mesh 与场景实例信息。","",
        "语义图记录同一实例的表面采样点以及从地面候选位置可见的比例、推荐朝向；通行图提供可站立区域和最后一步的栅格通行检查。每实例按三角面积取 48 个表面点，用真实场景三角面的首次射线交点、相机高度和视场评估可见性。选点保留至少 4/48 可见且达到该实例最高可见比例 65% 的候选，从可达候选中选栅格路程最短的。选点单项在无合格路线时允许回退到原范围。","",
        "停车组从真实连续位置和当前朝向复检至少 4/48 个可见表面点。必要时执行转向。进入旧目标区而未通过核验时，可否决停车并重新寻找合格位置。因此只改停车组保留原始首次选点，停车被否决后允许重选。原版及只改选点组继续执行原停车规则。没有使用 API。",""]
    summaries={}
    for k,title in [("pilot","71 条已知分歧任务"),("val","42 个场景的 1,248 条原始验证任务"),("other1177","去除 71 条诊断任务后剩余的 1,177 条"),("blind","两个独立场景的冻结任务")]:
        f=RES/(k+"-summary.json")
        if not f.exists():continue
        x=json.loads(f.read_text());summaries[k]=x
        docs+=["## "+title,"","| 方法 | 成功数 | SR | SPL | 可计 SPL 数 | 较原版追回 | 较原版丢失 | 共同成功实际路程差 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in x:
            length=r["common_mean_length_diff_m"]
            docs.append(f"| {names[r['method']]} | {r['hits']}/{r['n']} | {r['sr']:.2%} | {r['spl']:.4f} | {r['n_spl']} | {r['recovered']} | {r['lost']} | {length:+.3f} 米 |" if length is not None else f"| {names[r['method']]} | {r['hits']}/{r['n']} | {r['sr']:.2%} | {r['spl']:.4f} | {r['n_spl']} | {r['recovered']} | {r['lost']} | — |")
        docs.append("")
        if k=="val":
            docs+=["| 方法 | SR 配对差的 95% 区间（百分点） | SPL 配对差的 95% 区间 | 通过可见性检查而停车的任务 | 否决原停车的任务 |","|---|---:|---:|---:|---:|"]
            for r in x[1:]:
                lo,hi=r["sr_delta_ci"];a,b=r["spl_delta_ci"]
                docs.append(f"| {names[r['method']]} | [{lo*100:+.2f}, {hi*100:+.2f}] | [{a:+.4f}, {b:+.4f}] | {r['confirmed_stops']} | {r['vetoed']} |")
            docs+=["","区间采用按场景整体配对重抽样 20,000 次的经验百分位数。全量含已知分歧任务；1,177 条补充统计仍来自同一验证集。各方法额外地面证据、内存、建图和查询用时未做等资源配平。",""]
        if k=="blind":
            docs+=["按预先声明的哈希顺序从 HSSD 官方训练划分取两个不属于本轮验证集的场景，场景内每个实际存在的目标类别固定至多两条官方任务。此处研究方法未训练，阈值和规则与原验证集相同。这是项目独立场景小样本，单列报告。",""]
    if "val" in summaries:
        x=summaries["val"]
        docs+=["## 机制检查","",
            "找椅子 102344529/12 的旧版计划终点距官方视点 1.283 米，实际停在 1.363 米。下表沿用该任务原目标类别和评分。","",
            "| 条件 | 第一个计划终点（行、列） | 停车时至最近官方视点 | 是否成功 |","|---|---|---:|---:|"]
        data=json.loads((OUT/"runs/val/102344529/12.json").read_bytes())
        for m,t in data.items():
            docs.append(f"| {names[m]} | {t['trace'][0]['endpoint_rc'] if t['trace'] else '未规划'} | {t['final']:.3f} 米 | {t['success']} |")
        docs+=["","原版已逐任务和既有动作、位置及原分数核对。四组独立重置模拟器；公开评分视点只进入评分器。已知分歧任务只计入全量一次。",""]
    if (RES/"both-vs-select.json").exists():
        pair=json.loads((RES/"both-vs-select.json").read_text())["val"]
        docs+=["## 停车复检在选点改进之上的额外作用","",f"全量配对中，仅联合版成功 {pair['both_only']} 条，仅选点版成功 {pair['select_only']} 条；联合版减选点版的 SPL 为 {pair['spl_both_minus_select']:+.4f}。两个开关是独立实验变量，收益可重叠。",""]
    if "blind" in summaries:
        docs+=["新场景预检发现 Habitat 对筛选后加载的 episode 从零重编号。正式评测逐条核对原始类别、起点、朝向与目标键，恢复原始 ID 后按其种子重新执行。预检轨迹独立归档，不参与表中指标。",""]
    (RES/"四组配对实验.md").write_text("\n".join(docs)+"\n",encoding="utf-8")
if __name__=="__main__":main()
