"""Write the paired HSSD report from audited full-episode records."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def write_report():
    scripts = Path(__file__).resolve().parent
    out = scripts / "association-ablation-v1"
    summary = json.loads((out / "comparison.json").read_text())
    if not summary["complete"]:
        raise ValueError("Full coverage for all four methods is required")
    with (out / "all-episodes.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    names = {
        "official": "HSSD 作者发布策略",
        "dual": "已知 Mesh 双图",
        "clio": "Clio-batch 地图＋共用规划器",
        "association_off": "同 Mesh、同实例、同规划器，关闭预存关联",
    }
    assert len(rows) == len({row["key"] for row in rows}) == summary["expected"]
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["key"].split("/")[0]].append(row)
    assert len(by_scene) == summary["scenes"]
    with (out / "per-scene.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["scene", "episodes", "method", "successes", "SR",
                         "common_SPL_count", "common_SPL"])
        for scene, episodes in sorted(by_scene.items()):
            finite = [r for r in episodes if all(r[m + "_SPL"] != "" for m in names)]
            for method in names:
                hits = sum(int(float(r[method + "_SR"])) for r in episodes)
                writer.writerow([scene, len(episodes), method, hits, hits / len(episodes),
                                 len(finite), mean(float(r[method + "_SPL"]) for r in finite) if finite else ""])
    n = len(rows)
    k = summary["common_SPL_count"]
    a = summary["association"]
    clio = summary["clio_coverage"]
    versus_clio = summary["dual_vs_clio"]
    versus_official = summary["dual_vs_official"]
    undefined_start = sum(r["shared_initial_geodesic"] == "" for r in rows)
    lines = [
        "# 已知 Mesh 下的目标导航与双图关联消融",
        "",
        f"106 上共完成 {len(by_scene)} 个 HSSD 场景、{n:,} 条 ObjectNav 验证任务。四组按冻结的原始任务 ID 配对，分别在 Habitat 执行动作。逐条核验了起点、类别、随机种子、初始测地距离和轨迹长度记录。",
        "",
        "| 方法 | 成功／全部任务 | SR | 共同有效任务上的 SPL |",
        "| --- | ---: | ---: | ---: |",
    ]
    for m, label in names.items():
        t = summary["methods"][m]
        lines.append(f"| {label} | {t['successes']}/{n} | {t['SR']:.2%} | {summary['common_SPL'][m]:.4f} |")
    lines += [
        "",
        f"SR 保留全部 {n:,} 个任务。原生 SPL 在四组共同有定义的 {k:,} 条上取均值。原始起点到官方目标视点的测地距离非有限的有 {undefined_start} 条。逐任务表保留缺失值。原评分要求在符合条件的官方视点测地距离小于 0.1 米时执行 STOP，最多 500 步。",
        "",
        "## 只开关预存关联",
        "",
        f"开关两组各自独立执行了 {a['paired']:,} 条，有 {a['same_actions']:,} 条动作序列逐项相同、{a['same_poses']:,} 条位置序列逐项相同。仅开启时成功 {a['on_only']} 条，仅关闭时成功 {a['off_only']} 条，逐条 SPL 不同的有 {a['differing_SPL']} 条。",
        "",
        "两组读取同一份已知 Mesh、实例类别、当前位姿和通行栅格，共用多源 Dijkstra、终点选择、控制器及评分器。开启时，编译目标就把语义区域与可站立区域求交，并存下每格的实例归属。关闭时，在查询路径和判断停车时才求交。当前通行格始终属于原可站立区，因此两种求交方式给出相同的合法终点。实例归属字段在这一版仅参与日志记录。这个对照测量静态任务的决策和到达表现；动态变化的更新用时和内存须另行测量。",
        "",
        "## 两个外部系统的结果能说明什么",
        "",
        f"- 与官方发布策略配对，双方均成功 {versus_official['both']} 条，仅双图成功 {versus_official['only_dual']} 条，仅发布策略成功 {versus_official['only_comparator']} 条。发布策略使用作者公布的 HSSD 预训练、面向 HM3D 评估选出的权重，在线读取 RGB、GPS、罗盘和目标类别。双图能直接读取已知实例标注、位姿和可通行空间。这组差值衡量整个系统表现。",
        f"- 与 Clio 适配版配对，双方均成功 {versus_clio['both']} 条，仅双图成功 {versus_clio['only_dual']} 条，仅 Clio 成功 {versus_clio['only_comparator']} 条。Clio 每个场景使用预设的 16 个视图、匿名实例掩码和视觉特征建图，运行作者的 Clio-batch 聚类，再接入共用规划器。{clio['no_category']} 条任务在 Clio 地图中没有该类别的候选，{clio['first_step_stop']} 条在第一步结束。仅双图成功的任务中，{clio['dual_wins_without_clio_category']} 条对应 Clio 地图缺少该类候选，另有 {clio['dual_wins_with_clio_category']} 条在存在候选的条件下产生差异。后者还需核对所选实例、边界和停靠点才能归因。",
        "",
        "## DovSG 验收",
        "",
        "DovSG 在两个预先选定的场景用相同的 16 个视图建图，使用自身的识别、掩码与多视图关联。按原来的多视图筛选条件，两个场景均未保留可查询实例。12 条真实执行均在第一步 STOP，成功 0/12，SPL 为 0。事后独立可见性核验显示没有一个原始目标类别实例在三个视图中可见。按小样本验收条件，本轮到此为止。这个数值只适用于这 12 条。",
        "",
        "同目录的 all-episodes.csv 保存原始任务 ID、各方法分数、候选类别覆盖及轨迹比对结果；per-scene.csv 给出按场景汇总的配对指标；comparison.json 保存机器可读的总计。各方法逐步动作、位姿、报告所用权重和冻结配置保存在 106 的 paper-baselines-20261126 实验目录。",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_report()
