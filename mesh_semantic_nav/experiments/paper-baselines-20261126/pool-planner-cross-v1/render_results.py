"""Render the checked paired tables from the full cohort."""
import csv
from pathlib import Path
import sys


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def render(base, phase):
    base = Path(base)
    pools = read(base / "pools" / (phase + "-metrics.csv"))
    route = read(base / "route" / (phase + "-metrics.csv"))
    pairs = read(base / "route" / (phase + "-paired.csv"))
    comparisons = read(base / "pools" / (phase + "-paired.csv"))
    names = {"wide": "6 m 候选区", "geometry": "几何近物区", "dual": "双图停靠区",
             "mapg": "MAPG 打分", "visibility": "本文可见性选点",
             "detour": "Habitat/Detour", "hov": "HOV-SG 多高度骨架"}
    def heading(title):
        return ["", "## " + title, ""]
    def table(columns, rows):
        return ["| " + " | ".join(columns) + " |",
                "| " + " | ".join("---" for _ in columns) + " |"] + [
                "| " + " | ".join(map(str, r)) + " |" for r in rows]
    def rate(row):
        return f"{100*float(row['sr']):.2f}%"
    def spl(row):
        return f"{float(row['spl']):.4f}"
    lines = ["# 固定实例选点与多高度规划" + ("全量结果" if phase=="full" else "小样本结果")]
    for ds in ("hssd", "mp3d"):
        ss = [r for r in pools if r["dataset"] == ds]
        lines += heading(ds.upper() + " 固定实例")
        eligible = ss[0]["spl_n"]
        total = ss[0]["tasks"]
        n_nonempty = ss[0]["nonempty_matched"]
        lines += [f"共 {total} 条。候选数配平后有 {n_nonempty} 条能给六组都提供至少一个候选。SR 使用全部任务，SPL 使用起始测地距离有效的 {eligible} 条。", ""]
        cells = []
        for row in ss:
            p, m = row["method"].split("/")
            cells.append([names[p], names[m], row["nonempty_raw"], row["candidate_has_official"],
                          row["selected_official"], row["hits"], rate(row), spl(row)])
        lines += table(["候选区", "选点", "配平前有点", "配平后有合格点", "选中合格点", "实际停对", "SR", "SPL"], cells)
        lines += ["", "同一条任务上的配对得失。A 和 B 的位置固定，单侧命中表示另一组在该条失败。", ""]
        rr = [r for r in comparisons if r["dataset"] == ds and r["scene"] == "ALL"]
        def group(name):
            p, m = name.split("/")
            return names[p] + " · " + names[m]
        lines += table(["A", "B", "都成功", "仅 A", "仅 B", "都失败", "B 净增"],
                       [[group(q["first"]), group(q["second"]), q["both"], q["first_only"],
                         q["second_only"], q["neither"], q["net_second"]] for q in rr])
    lines += heading("共享多高度候选的路线对照")
    lines += table(["数据集", "规划器", "任务", "成功", "SR", "有效 SPL 数", "SPL"],
                   [[q["dataset"].upper(), names[q["method"]], q["tasks"], q["hits"], rate(q), q["spl_n"], spl(q)] for q in route])
    lines += [""] + table(["数据集", "共同成功", "仅 Detour", "仅 HOV-SG", "共同失败"],
                          [[q["dataset"].upper(), q["both"], q["first_only"], q["second_only"], q["neither"]]
                           for q in pairs if q["scene"]=="ALL"])
    lines += heading("如何解读")
    lines += ["固定实例六组只改变候选区与打分方法。候选正式合格指距离任一官方类别视点的测地距离小于 0.1 m。选定点与实际停车点可能不同，因此“选中合格点”和“实际停对”可能向两个方向变化。MAPG 为作者空间打分模块适配。",
              "", "规划器组共用该类别所有可用实例、多高度停靠点和停车复核，HOV-SG 使用作者的 Voronoi 骨架组件。固定实例与自由选择类别实例对应不同问题，应各自组内比较。"]
    path = base / (phase + "-report-zh.md")
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(render(*sys.argv[1:]))

