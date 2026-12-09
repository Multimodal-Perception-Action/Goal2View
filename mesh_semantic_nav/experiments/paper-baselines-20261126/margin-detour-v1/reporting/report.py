import csv
import hashlib
import json
import statistics as st
from pathlib import Path

root=Path(__file__).resolve().parents[1]
def js(n): return json.loads((root/n).read_bytes())
def rows(n):
    with (root/n).open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def pct(v): return f"{v:.2%}"
s=js("full-summary.json")
d=js("diagnosis.json")
full=rows("full-episodes.csv")
lookup={(r["dataset"],r["key"]):r for r in full}
assert len(lookup)==len(full)==3443
pilot=rows("pilot-episodes.csv")
assert all(lookup[r["dataset"],r["key"]]==r for r in pilot)
old={(r["dataset"],r["key"]):r for r in rows("../conditional-stance-v1/full-episodes.csv")}
assert old.keys()==lookup.keys()
assert all(r["digest"]==old[k]["digest"] and r["margin_hit"]==r[("cond" if r["chosen"]==r["proposal"] else "short")+"_hit"] for k,r in lookup.items())
co=js("../near-route-stance-v1/cohort.json")
focus=[]
for name in ("mapg_only","ours_only"):
    for k in co[name]:
        r=lookup["mp3d",k]
        focus.append(dict(group=name,previously_rescued=int(name=="mapg_only" and r["cond_hit"]=="1"),**r))
with (root/"MP3D专项配对.csv").open("w",encoding="utf-8-sig",newline="") as f:
    out=csv.DictWriter(f,focus[0].keys());out.writeheader();out.writerows(focus)
text=["# 停车余量与绕路代价对照","",
      "固定实例、候选、控制器、循环停车策略及评分。在 106 的 Habitat 中实跑新策略并复用三个已冻结版本的轨迹。专项包含在全量内。","","## HSSD 历史轨迹回放","",
      "选取原站位最终停车成功、重排路径至少长 1 毫米的任务。执行双方原动作，逐步核对位置；官方停车余量取 0.10 米减去实际停车点到官方目标视点集合的导航距离，负值表示在阈值外。地图代理余量取半步内可通行、近物且可见的方向数（共八个）。","",
      "| 旧版 | 路程增加的条数 | 重排后成功 | 平均多走 | 方向数平均增加 | 实际停车余量平均变化 | 实际余量增加／减少／持平（1 毫米容差） |",
      "|---|---:|---:|---:|---:|---:|---:|"]
for k,label in (("always","每次重排"),("cond","条件重排")):
    m=d[k]
    up=m["margin_gain_over_mm"];down=m["margin_loss_over_mm"]
    text.append(f"| {label} | {m['n']} | {m['new_success']} | {100*m['extra_actual_m']:.2f} cm | {m['predicted_support_gain']:.2f} | {100*m['mean_margin_gain_m']:+.2f} cm | {up}／{down}／{m['both_stop']-up-down} |")
    assert m["both_stop"]<=m["n"]
text+=["",f"两次都执行 STOP 的条数分别为 {d['always']['both_stop']} 和 {d['cond']['both_stop']}，实际停车余量只在这些任务上配对计算。条件重排的实际余量变化中位数约为 {round(d['cond']['median_margin_gain_m']*1000)} 毫米。两个回放集合有重叠。","","## 新规则与专项","",
      "沿用原条件重排产生的备选站位。当多容忍的方向数 × 一个前进步长 / 8 ≥ 多走的计划距离，且通过方向确有增加时，才换到备选。该换算是一条预先固定的几何启发式。实际 STOP 余量及官方视点只在执行后评分。","",
      f"MP3D 之前追回的 28 条本轮仍成功 {s['rescued28']['hits']} 条。原 MAPG 独胜组成功 {s['mapg52']['hits']}/52，原最短路独胜组成功 {s['ours17']['hits']}/17。","",
      f"HSSD 定向绕路样本的 {s['detour_extra']['n']} 条四方共同成功轨迹上，条件重排相对原最短路平均多走 {100*s['detour_extra']['cond']:.2f} cm，新版平均多走 {100*s['detour_extra']['margin']:.2f} cm。该组按历史绕路情况选取，全量用于衡量整体效果。","","## 原评分全量结果","",
      "| 数据集 | 选点 | 成功 | SR | SPL | 四方共同成功平均实际路程（米） |","|---|---|---:|---:|---:|---:|"]
for ds in ("hssd","mp3d"):
    for name,label in (("short","原最短路"),("always","每次重排"),("cond","仅敏感时重排"),("margin","余量与绕路代价门槛")):
        m=s[ds][name]
        text.append(f"| {ds.upper()} | {label} | {m['hit']}/{m['n']} | {pct(m['sr'])} | {m['spl']:.4f} | {m['common_m']:.4f} |")
text+=["","SR 用全部任务。SPL 用原评分有效条目，HSSD 为 1,217、MP3D 为 2,195。平均实际路程按运动轨迹累计，均在四种方法共同成功的相同任务上计算。"]
for ds in ("hssd","mp3d"):
    m=s[ds];a=m["margin"];c=m["cond"];o=m["short"];pair=m["vs_cond"]
    text+=["",f"- {ds.upper()} 共 {a['common_n']} 条四方共同成功。新版相较条件重排平均节省 {100*(c['common_m']-a['common_m']):.2f} cm，相较原最短路平均多走 {100*(a['common_m']-o['common_m']):.2f} cm。此前会换点的 {m['proposed']} 条中，本次换点 {m['switched']} 条。相较条件重排新增 {pair['gains']} 条成功、失去 {pair['losses']} 条。"]
lost=[lookup["mp3d",key] for key in s["rescued28"]["lost"]]
if lost:
    text+=["",f"MP3D 之前追回、本轮又失去的 {len(lost)} 条全部保留了原站位。备选相对原位的计划绕路中位数为 {100*st.median(float(r['cost_m']) for r in lost):.2f} cm；按新规则可接受的额外距离中位数为 {100*st.median(float(r['credit_m']) for r in lost):.2f} cm。"]
    assert all(r["old"]==r["chosen"]!=r["proposal"] and float(r["cost_m"])>float(r["credit_m"]) for r in lost)
text+=["",f"HSSD 指定绕路组在上一版中的平均计划绕路为 {100*d['cond']['extra_plan_m']:.2f} cm，实际执行平均多走 {100*d['cond']['extra_actual_m']:.2f} cm。规划成本和实际运动成本的偏差同样影响换点决策。"]
(root/"停车余量与绕路对照.md").write_text("\n".join(text)+"\n",encoding="utf-8")
print("\n".join(text))

