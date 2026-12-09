import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]


def data(file):
    with (ROOT/file).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def stored(file):
    return json.loads((ROOT/file).read_bytes())


def fmt(val):
    return f"{100*val:.2f}%"


def run():
    diag=stored("diagnosis-summary.json")
    records=data("diagnosis-125.csv")
    detailed=data("diagnosis-paired-trajectories.csv")
    pilot=stored("pilot-summary.json")
    full=stored("full-summary.json")
    pairs=data("full-paired.csv")
    bykey={(r["dataset"],r["key"],r["method"]):r for r in pairs}
    timeouts=[r for r in detailed if r["method"]=="visibility" and r["last_action"]!="0"]
    stopped=[r for r in records if r["class_of_failure"].startswith("stop_")]
    lines=["# 已选合格终点的闭环停车回放",
           "",f"HSSD 固定实例、双图停靠区及可见性选点的 125 条旧版失败全部重放。另重放 MAPG 在相同实例及候选集合上的 125 条轨迹。",
           f"逐步回放与原始记录位置最大差 {diag['max_replay_error_m']:.6f} m。全部命中标签按原 Habitat VIEW_POINTS 和 STOP 计分。",
           "", "## 原因核验","",
           f"- {len(timeouts)} 条耗尽 500 步。{sum(r['first_eligible_stop_tick']!='' for r in timeouts)} 条在还能发出 STOP 时已进入成功区，最终有 {diag['visibility']['timeout']['finals_eligible']} 条的位置仍合格。",
           f"- 超时轨迹中，最后连续三圈的动作和毫米级位置、朝向重复的有 {diag['visibility']['timeout']['periodic_last_three_laps']} 条。距选定目标最近的测地距离中位数为 {diag['visibility']['timeout']['min_goal_residual_median']:.3f} m。",
           f"- {len(stopped)} 条实际发出了 STOP，却停在合格区外。原因字段和逐步距离列在下表。",
           f"- 标记目标离评分外边界不超过 2 cm 的有 {diag['visibility']['all']['official_margin_le_2cm']}/125。该诊断以 0.10 m 减去目标到最近官方视点的测地距离计算余量，可与上述执行原因重叠。",
           f"- MAPG 在同一批旧任务中成功 {diag['mapg_success']}/125。两种方法在 {diag['same_goal']} 条选择了完全相同的点。",
           "", "| 已 STOP 的任务 | 原终止原因 | 余量 (cm) | 停下距官方视点 (cm) | 曾在时限内进入合格区 |","|---|---|---:|---:|---|"]
    for r in stopped:
        lines.append(f"| {r['key']} | {r['reason']} | {100*float(r['margin_m']):.2f} | {100*float(r['actual_official_distance_m']):.2f} | {'是' if r['first_possible_stop_step'] else '否'} |")
    lines+=["","## 修订和原评分回归","",
            "目标实例、候选、选定终点、动作大小、朝向要求和时限均冻结。新规则只处理近终点重复动作，在两轮动作和位姿都重合、距选定点不超过一个前进步长时，等到该轮最接近目标的位置，转向目标并执行 STOP。决策仅读取仿真位姿、自己的动作历史与选定目标。官方视点供离线回放诊断和评分使用。",
            "","| 阶段 | 数据集与选点器 | 成功数（旧→新） | SR（旧→新） | SPL（旧→新） | 追回 / 丢失 |","|---|---|---:|---|---|---:|"]
    for phase,label,group in [(pilot,"原小样本","/original12"),(full,"全量","")]:
        for ds in ("hssd","mp3d"):
            for m in ("visibility","mapg"):
                r=phase[ds+"/"+m+group]
                lines.append(f"| {label} | {ds.upper()} · {m} | {r['old_hits']} → {r['new_hits']} / {r['n']} | {fmt(r['old_sr'])} → {fmt(r['sr'])} | {r['old_spl']:.4f} → {r['spl']:.4f} | {r['rescued']} / {r['lost']} |")
    rows=[r for r in records if r["repeat_period"] and bykey["hssd",r["key"],"visibility"]["hit"]=="1"]
    if rows:
        e=rows[0];new=bykey["hssd",e["key"],"visibility"]
        lines+=["",f"例如 {e['key']}，旧版第 {e['first_possible_stop_step']} 个动作后已可成功 STOP，末段每 {e['repeat_period']} 个动作重复。新版保留同一终点，在第 {new['steps']} 个动作完成停车。"]
    r=full["hssd/visibility/diagnosed125"];c=pilot["hssd/visibility/challenge8"]
    remaining=[(z,bykey["hssd",z["key"],"visibility"]) for z in records if bykey["hssd",z["key"],"visibility"]["hit"]=="0"]
    recovered=[int(bykey["hssd",z["key"],"visibility"]["steps"]) for z in records if bykey["hssd",z["key"],"visibility"]["hit"]=="1"]
    lines+=["",f"专项 8 条中，{c['rescued']} 条恢复。原 125 条全量回放中，新规则追回 {r['rescued']} 条，追回任务的停车步数中位数为 {median(recovered):g}。HSSD 全量 SPL 的有效分母为 {full['hssd/visibility']['spl_n']}，MP3D 为 {full['mp3d/visibility']['spl_n']}。SR 使用全部任务。小样本已包含在全量中。此处是固定实例与固定终点的对照。",
            "", "## 原 125 条中仍然失败的任务", "",
            "| 任务 | 原因（旧→新） | 新版动作数 | 新版最终距官方视点 (m) |", "|---|---|---:|---:|"]
    for z,rr in remaining:
        lines.append(f"| {z['key']} | {z['reason']} → {rr['reason']} | {rr['steps']} | {float(rr['final']):.4f} |")
    (ROOT/"回放与全量结果.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":run()

