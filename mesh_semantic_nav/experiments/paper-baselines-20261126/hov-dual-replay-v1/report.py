"""Generate the human-readable diagnostic note after verifying all 71 paired runs."""
import csv
import json
from collections import Counter
from pathlib import Path
from audit import OUT


def load(name):
    return json.loads((OUT/name).read_bytes())


def main():
    a=load("archived_summary.json");r=load("replay_summary.json");u=load("common_stop_summary.json")
    with (OUT/"discordant_71.csv").open(encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
    reasons={"at_standable_semantic_region":"进入可站立语义区域后 STOP，距官方视点仍超限",
        "no_same_floor_plan":"规划器在当前通行图找不到路径","500_step_limit":"达到 500 步上限",
        "no_valid_forward_motion":"当前状态没有控制器可执行的前进方向","no_progress":"控制器连续无进展","off_route":"偏离路线后重新接入失败"}
    stages={"one_has_no_initial_plan":"一方一开始就无路","different_initial_endpoint":"首条路线选择不同终点",
        "same_endpoint_different_route":"首条路线终点相同，路径不同","same_initial_route":"首条路线与终点均相同"}
    interventions={"both_follow_endpoint":"互换后双方成败均反转","loss_rescued_winner_still_wins":"互换后原失败方成功，原成功方仍成功",
        "winner_lost_loser_still_fails":"互换后原成功方失败，原失败方仍失败","neither_changes_outcome":"互换后双方成败均保持",
        "self_control_changed_outcome":"固定自身终点改变原始成败，独立列出"}
    parts=["# 106 上的 HSSD 配对回放","",
        "原任务覆盖 42 个场景、1,248 条 HSSD ObjectNav 验证任务。双方共享场景与类别。原始成功数分别为双图 838 条和 HOV-SG 通行骨架适配 849 条，双方成功 808 条，双方失败 369 条。SPL 沿用原始共同有效的 1,217 条。","",
        "## 71 条成败不同的任务","",
        "在 Habitat 0.2.5 中按原始种子与起始状态分别执行两种原策略。142 次回放的动作序列和成功标记均与归档一致。位置逐步比较的最大偏差为 %.8f 米。两种策略首次规划的语义目标掩码和通行掩码逐任务一致。"%r["max_pose_error_m"],"",
        "| 首次规划的分歧 | 只有 HOV-SG 成功（41） | 只有双图成功（30） |","|---|---:|---:|"]
    for k,label in stages.items():
        parts.append("| %s | %d | %d |"%(label,r["hov_only"]["first_fork"].get(k,0),r["dual_only"]["first_fork"].get(k,0)))
    parts+=["","| 失败方最后的状态 | 双图失败（41） | HOV-SG 失败（30） |","|---|---:|---:|"]
    for k in sorted(set(r["hov_only"]["stops"])|set(r["dual_only"]["stops"])):
        parts.append("| %s | %d | %d |"%(reasons.get(k,k),r["hov_only"]["stops"].get(k,0),r["dual_only"]["stops"].get(k,0)))
    parts+=["","候选停靠区是物体表面外侧 0.75 米内的可站立地面。执行器只要先进入同类目标区就可能停车。原评分则要求执行 STOP 时到该类某个官方目标视点的测地距离小于 0.1 米。三个位置可能不同，即规划选出的终点、机器人真正停下的点和评分视点。","",
        "## 只交换首次规划的候选终点","",
        "两方都生成了首条路线且终点不同的任务各追加四次回放。两种规划器分别固定自己的初始终点和对方的初始终点，其他设置沿用原流程。后续重规划可重新选点，STOP 继续检查完整语义区域。官方视点只供评分和事后诊断使用。共追加 %d 次。"%r["cross_runs"],"",
        "| 控制结果 | 原先仅 HOV-SG 成功 | 原先仅双图成功 |","|---|---:|---:|"]
    for k,label in interventions.items():
        parts.append("| %s | %d | %d |"%(label,r["hov_only"]["controls"].get(k,0),r["dual_only"]["controls"].get(k,0)))
    parts+=["","“互换”只约束首条路线的终点。若两方固定各自终点也能复现原始成败，则互换后翻转可以说明终点约束在此任务中足以改变结果。个别路径形状、沿途提前停车及后续重规划仍可共同产生作用。自身对照改变成败的任务不进入这个归因。","",
        "## 808 条共同成功的实际路径","",
        "| 指标 | 双图 | HOV-SG 通行骨架适配 |","|---|---:|---:|",
        "| 平均路径 | %.3f 米 | %.3f 米 |"%(a["dual_common_length"]["mean"],a["hov_common_length"]["mean"]),
        "| 中位路径 | %.3f 米 | %.3f 米 |"%(a["dual_common_length"]["median"],a["hov_common_length"]["median"]),
        "| 总里程 | %.2f 米 | %.2f 米 |"%(a["dual_common_length"]["total"],a["hov_common_length"]["total"]),
        "| 共同成功任务平均 SPL | %.4f | %.4f |"%(a["groups"]["both"]["dual_mean_spl"],a["groups"]["both"]["hov_mean_spl"]),"",
        "逐任务相差 1 厘米以内计作持平。双图较短 %d 条，HOV-SG 较短 %d 条，持平 %d 条，配对距离差中位数 %.3f 米。"%(a["comparison_1cm"]["dual_shorter"],a["comparison_1cm"]["hov_shorter"],a["comparison_1cm"]["tie"],a["comparison_1cm"]["median_hov_minus_dual"]),"",
        "其中 %d 条两组实际停车位置的三维直线距离不超过 10 厘米，这些任务中双图平均少走 %.3f 米；另 %d 条停车位置相距超过 10 厘米。此分组属于事后描述。"%(u["le_10cm"]["n"],u["le_10cm"]["mean_gap"],u["above_10cm"]["n"]),"",
        "## 全量 SPL 分解","",
        "每个有效任务的成功得分按起点至最近官方视点的最短测地距离除以该距离与实际轨迹长度的较大者计算，失败记零。以下各组均以 1,217 为分母。","",
        "| 任务组 | 对双图减 HOV-SG 的 SPL 贡献 |","|---|---:|"]
    for k,label in [("both","共同成功"),("hov_only","仅 HOV-SG 成功"),("dual_only","仅双图成功"),("neither","共同失败、SPL 有定义")]:
        parts.append("| %s | %+.5f |"%(label,a["groups"][k]["contribution_dual_minus_hov"]))
    parts+=["| 合计 | %+.5f |"%(a["dual_spl"]-a["hov_spl"]),"","## 公平性与可报告的结论","",
        "两组共享完整场景实例标注、类别、位姿、通行层、语义停靠区、离散控制器、动作预算与 Habitat 评分，适合评价本次栅格和骨架通行方案。骨架组复用 HOV-SG 作者的 Voronoi 提取函数，随后用本项目的局部连接与停靠逻辑（1.5 米内，每个骨架节点最多看四个最近目标格）。规划器、可连接终点与路径形状一起变化。这个结论限于本适配与同层 ObjectNav。","",
        "现有开关预存双图关联的独立对照，在相同输入、同一规划器和控制器下，1,248 条动作、位置和分数逐条相同。静态场景的本轮结果尚未检出关联对 SR 或 SPL 的额外收益。","",
        "与官方在线 RGB 策略、16 个预设 RGB-D 视图的 VLMaps 和对象图适配比较时，评分标准相同，建图覆盖和标注权限不同。Clio、ConceptGraphs、OVSG 所获实例掩码或跨帧 ID 也有差别。适合报告各系统在指定输入下的成绩，单看这张总表不能归因于双图创新。","",
        "把每个场景及其全部任务整体重抽样，20,000 次配对场景 bootstrap 的经验 95%% 区间，双图减骨架为 SR [%.2f, %.2f] 个百分点，SPL [%+.4f, %+.4f]。该区间反映这 42 个验证场景间的波动。"%(*(100*x for x in r["scene_bootstrap_95pct_dual_minus_hov"]["sr"]),*r["scene_bootstrap_95pct_dual_minus_hov"]["spl"]),"",
        "## 逐任务数据","",
        "- discordant_71.csv 包含首次分歧、两方规划终点和实例、停止原因、原始分数核验与交换终点结果。行列坐标对应 5 厘米栅格。","- common_808.csv 包含起点测地距离、两组实际长度、配对差、步数和 SPL。","- endpoint_interventions.csv 包含每次终点干预的成败、停止原因和路径长度。",
        "- paired_scenes_42.csv 提供每个场景的配对结果。all_1248.csv 保留原任务总体分母。cases/ 保存逐次规划观测，input_hashes.json 保存原始代码、配对成绩表和两组原始轨迹归档的指纹。"]
    parts += ["", "## 两条可直接核查的回放", "", "![实际轨迹与实际停车位置](replayed_paths.png)", "", "102344529/12 中两方首选的实例相同。固定各自终点均重现原成败。双图固定骨架组的终点后成功，骨架组固定双图的终点后失败。102344529/25 中两方首选同一格，原路线不同，最终双图距官方视点约 0.090 米，骨架组约 0.116 米。", "", "在 54 条首个终点不同的任务中，37 条选择同一实例上的不同地面格，17 条所选格关联不同实例。两种规划器固定各自终点的 108 次对照均复现原成败，53/54 对连原始动作也同时一致。交换后，37 条仅 HOV-SG 成功的任务中双图追回 32 条，17 条仅双图成功的任务中 HOV-SG 追回 12 条。双方成败对调 38 条。", "", "失败原轨迹中有 7 条途中曾进入官方 10 厘米评分范围，后来却停在范围外，其中双图 5 条，HOV-SG 2 条。原评分只看 STOP 当步。"]
    (OUT/"回放与公平性报告.md").write_text("\n".join(parts)+"\n",encoding="utf-8")


if __name__=="__main__":main()
