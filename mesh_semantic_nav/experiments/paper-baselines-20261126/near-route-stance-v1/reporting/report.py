import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parents[1]

def table(file):
    with (ROOT/file).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def data(file):
    return json.loads((ROOT/file).read_bytes())

def main():
    stats=data("full-summary.json")
    subset=data("cohort.json")
    diag=table("diagnosis-43.csv")
    bounds={r["key"]:r for r in table("alternatives-43.csv")}
    rows=table("full-episodes.csv"); by={(r["dataset"],r["key"]):r for r in rows}
    assert len(by)==len(rows)==1248+2195
    assert all(stats[ds][m]["hits"]==v for ds,m,v in [
            ("hssd","old",1025),("hssd","mapg",1021),("mp3d","old",1731),("mp3d","mapg",1766)])
    pilot=data("pilot-summary.json")
    for group in subset:
        assert pilot[group]==stats[group]
    assert len(bounds)==len(diag)==43
    shortlist=sum(int(r["eligible_in_near"])>0 for r in bounds.values())
    new_selected=sum(int(by["mp3d",k]["new_selected"]) for k in subset["diagnose"])
    assert new_selected<=shortlist
    detail=[]
    for r in diag:
        nr=by["mp3d",r["key"]]
        detail.append({**r,**{c:v for c,v in bounds[r["key"]].items() if c!="key"},
                       **{c:nr[c] for c in ("new_idx","old_support","new_support","extra_planned_m",
                                             "old_selected","mapg_selected","new_selected","old_hit","mapg_hit","new_hit",
                                             "old_length","mapg_length","new_length","new_reason")}})
    with (ROOT/"diagnosis-43-with-outcomes.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,detail[0].keys());writer.writeheader();writer.writerows(detail)
    extra=sorted(float(r["extra_m"]) for r in diag)
    step=float(next(iter(bounds.values()))["step_m"])
    lines=["# 固定实例和停车规则的站位排序对照","",
           f"MP3D 上逐条重放 43 条 MAPG 选中合格点且成功、原可见性选点选错且失败的任务。原选点 43/43 复现。MAPG 的目标全部通过可见性门槛，在最短路排序时落选。到 MAPG 终点比到原终点多走的计划路程范围为 {extra[0]:.3f}–{extra[-1]:.3f} m，中位数 {median(extra):.3f} m。",
           "",f"固定双图候选、目标实例和原可见性门槛，保留最短路线加一个前进步长内的候选（MP3D 为 {step:.2f} m）。每个候选周围选八个方向，模拟半个步长的位移，统计同时满足可站、距目标足迹不超过 0.75 m、目标仍可见的方向数。选通过数最多的候选，同分优先保留原选点，否则取较短路线。所有方法共用上轮的循环检测与停车规则。评分视点只用于事后核验。",
           "",f"43 条中，MAPG 自己的目标在这段路程范围内的有 {sum(r['within_one_step']=='True' for r in diag)} 条。若允许选其他候选，短名单里至少有一个官方合格点的有 {shortlist} 条；新版选中合格点 {new_selected} 条，实际停对 {stats['diagnose']['new']['hits']} 条。选中与最终停对分别计分。",
           "",f"冻结的 52 条 MAPG 独胜任务追回 {stats['mapg_only']['new']['hits']} 条，17 条原方法独胜任务保住 {stats['ours_only']['new']['hits']} 条。两组按旧结果选入，仅用于机制诊断。完整评测包含这些任务。",
           "","## 相同任务上的全量结果","",
           "| 数据集 | 选点器 | 成功数 | SR | SPL | 三种方法共同成功时的实际平均路程 |","|---|---|---:|---:|---:|---:|"]
    for ds in ("hssd","mp3d"):
        s=stats[ds]
        assert s["new"]["spl_n"]=={"hssd":1217,"mp3d":2195}[ds]
        for m,name in (("old","原最短路选点"),("mapg","MAPG 打分适配"),("new","近路程站位排序")):
            a=s[m];lines.append(f"| {ds.upper()} | {name} | {a['hits']}/{s['n']} | {a['sr']:.2%} | {a['spl']:.4f} | {s['common_three'][m]:.3f} m |")
    lines.append("")
    for ds in ("hssd","mp3d"):
        s=stats[ds];q=s["old_pair"]
        lines.append(f"- {ds.upper()} 共 {s['changed']} 条改变了选定点。较旧版追回 {q['gain']} 条、丢失 {q['loss']} 条。三方共同成功 {s['common_three']['n']} 条，路径长度由连续仿真位置累计。")
    e=next((r for r in detail if r["new_selected"]=="1" and r["new_hit"]=="1" and float(r["extra_m"])>.5 and r["new_idx"]!=r["mapg_idx"]),None)
    if e:
        lines+=["",f"实例 {e['key']}（{e['category']}）：到 MAPG 终点比原终点多走 {float(e['extra_m']):.3f} m。新版选了另一个只多走 {float(e['extra_planned_m']):.3f} m 的站位，八方向检查通过数从 {e['old_support']} 增至 {e['new_support']}，最终成功 STOP。这里比较的是计划测地长度，主表路径列使用实际执行长度。"]
    lines+=["","SR 使用全部冻结任务；SPL 分母分别为 HSSD 1,217 条、MP3D 2,195 条。逐场景表及逐任务表保留选点变化、支撑方向数、实际长度、命中及 SPL。旧版与 MAPG 使用前轮已完成的同规则配对结果，新版执行了全部闭环。"]
    scene=table("full-scenes.csv")
    for ds in ("hssd","mp3d"):
        ss=[r for r in scene if r["dataset"]==ds]
        dif=[int(r["new_hits"])-int(r["old_hits"]) for r in ss]
        lines.append(f"- {ds.upper()} 按场景相对旧版：净增 {sum(v>0 for v in dif)}，持平 {sum(v==0 for v in dif)}，净减 {sum(v<0 for v in dif)}。")
    (ROOT/"站位排序全量报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("verified",len(by),len(diag),shortlist,new_selected)

if __name__=="__main__":main()

