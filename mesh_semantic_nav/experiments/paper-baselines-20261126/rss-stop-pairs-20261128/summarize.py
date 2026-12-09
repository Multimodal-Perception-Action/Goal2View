"""Validate paired classifications, generate a Chinese index, and link to exact episode lists."""
import csv,json,statistics,hashlib
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parent
res=root/"results"
read=lambda path:list(csv.DictReader(path.open(encoding="utf8",newline="")))
allrows=read(res/"all-pairs.csv")
changes=read(res/"changed-outcomes.csv")
declined=read(res/"all-scoring-stops-declined.csv")
rays=[r for ds in ("hssd","mp3d") for r in read(res/f"ray-replay-{ds}.csv")]
key=lambda r:(r["dataset"],r["source"],r["key"])
cap=[r for r in changes if r["protocol"]=="capped"]
assert len(allrows)==9426 and len(changes)==578 and sum(r["common_prefix_error_m"]!="0.0" for r in allrows)==0
assert len(cap)==len(rays)==251 and {key(r) for r in rays}=={key(r) for r in cap}
assert all(int(r["visible_samples"])<4 for r in rays)
assert all(r["directly_tested_stop"]=="1" and r["off_hit"]=="1" for r in declined)
raydict={key(r):r for r in rays}
for r in changes:
    r["visible_at_divergence_of_48"]=(raydict[key(r)]["visible_samples"] if r["protocol"]=="capped" else "")
with (res/"changed-outcomes-with-rays.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(changes[0]));w.writeheader();w.writerows(changes)
rr=Counter((r["dataset"],r["source"],r["outcome"],int(r["visible_samples"])) for r in rays)
overview=json.loads((res/"summary.json").read_text())
rows=["# 停车复核逐任务审计","","106 上已有 Habitat 闭环轨迹的配对回放。每个数据集、协议和候选来源内用同一个场景与 episode ID 配对。相同任务可进入多组，9,426 是配对次数。场景与结果不因本次分析而变化。","",
"| 数据 | 协议／候选 | 配对 | 关→开成功数 | 挽回 | 退化 | 其中直接否决得分 STOP | 否决得分 STOP 后仍然成功 |","|---|---|---:|---:|---:|---:|---:|---:|"]
names={"grid/basic":"栅格，基础选点","grid/visible":"栅格，可见选点","capped/habitat":"同上限，Habitat 站位","capped/dual":"同上限，双图站位","holdout_grid/basic":"两栋留出建筑，栅格基础","holdout_grid/visible":"两栋留出建筑，栅格可见"}
for r in overview:
    rows.append("| {} | {} | {} | {} → {} | {} | {} | {} | {} |".format(r["dataset"].upper(),names[r["protocol"]+"/"+r["source"]],r["total"],r["off_hits"],r["on_hits"],r["rescued"],r["lost"],r["direct_lost"],r["direct_both_hit"]))
rows+=["","## 怎样读逐条记录","",
"- [全部配对](results/all-pairs.csv)保留相同结果。每行的 protocol、source、dataset、key 联合标识一对轨迹。archive_file 为 106 实验根目录下的原始轨迹，archive_sha256 可验证来源。",
"- [改变成败的 578 对](results/changed-outcomes-with-rays.csv)中，rescued 表示原先失败而复核后成功，lost 表示相反。first_difference_step 从 0 开始。directly_tested_stop 为 1 表示共同前缀后的第一处分歧是关复核版 STOP、开复核版转向或前进。关复核版的原评分给出当时停车会得到的分数。分歧前所有已保存的位置在数组精度下均一致。",
"- [原本可得分却被否决的全部 STOP](results/all-scoring-stops-declined.csv)保留后来仍能得分的任务。on_reason 解释终止方式，off_final_m 和 on_final_m 是各自最终到最近官方视点的测地距离，距离阈值为严格小于 0.1 米，超时不计成功。remaining_actions 是从分歧开始实际记录到的动作数，含第一个分歧动作。",
"- [按建筑成组重采样区间](results/paired-building-intervals.json)对应开复核相对关闭的 SR 百分点差。每次抽中整栋建筑并保留其全部任务，10,000 次，随机种子 20261128。小样本两栋建筑的区间仅描述该样本。",
"", "## 能区分的三种情况","",
"1. **复核挽回了原本会失败的 STOP。** HSSD 可见选点栅格的 102815835/6 在索引 67 原本会停在 0.137 米处，复核版选择左转，最终停在距视点 0.073 米处。该组 34 条挽回均在原 STOP 处第一次分歧。",
"2. **复核否决了原本会得分的 STOP。** 同组 102344529/15 在索引 20 原本会在 0.043 米处停车。复核版左转后耗尽 500 步，终止距离 0.048 米。该组 17 条属于直接误否决并最终丢分，另外 466 条直接否决后仍然成功。",
"3. **开复核版提前终止。** 同组剩余 3 条退化是 102343992/16、102815835/5、102815835/7。首次分歧是原版转向、开复核版因 no_same_floor_plan 发出 STOP。它们不计入直接误否决。",
"", "## 对位姿射线的二次复算","",
"对同候选上限下全部 251 个成败变化，读取存档最终实例、起始朝向、转向动作、实际位置、相机内参及当次实例几何，重算原 STOP 位置的 48 条可见性采样。下表的 0–3 是各可见样本数对应的任务数；4 为通过阈值。可见性复算仅覆盖该协议，其他协议在逐条表中留空。","",
"| 数据 | 候选 | 变化 | 可见 0 | 可见 1 | 可见 2 | 可见 3 |","|---|---|---|---:|---:|---:|---:|"]
for d,s,o in sorted({k[:3] for k in rr}):
    rows.append("| "+" | ".join([d.upper(),{"dual":"双图","habitat":"Habitat"}[s],{"rescued":"挽回","lost":"退化"}[o]]+[str(rr[d,s,o,i]) for i in range(4)])+" |")
rows+=["","在同上限 Habitat 站位的 237 条退化中，首次分歧有 233 次转向、4 次前进，最终全部超时。所有候选池都有距离原否决位置至少 15 厘米、按官方视点距离会合格的备选。两套数据每个任务此类备选数的中位数分别为 50、176。它们能否在剩余动作内实际到达，不能从这些位置标签单独确定。","",
"服务器目录为 /storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/rss-stop-pairs-20261128。源码和调用方式见 audit.py、ray_replay.py、building_intervals.py；未修改导航策略与原评分。"]
(root/"停车复核审计.md").write_text("\n".join(rows)+"\n",encoding="utf8")
print("Changed / audit / scoring stops declined:",len(changes),len(allrows),len(declined))
print("Visible samples:",sorted(rr.items()))
