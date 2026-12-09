"""Read completed paired evidence without overwriting old runs or claiming human GT."""
from pathlib import Path
from collections import Counter
from statistics import mean,median
from datetime import datetime,timezone,timedelta
import argparse,json,hashlib
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
p.add_argument('--replay');a=p.parse_args();r=Path(a.root);out=Path(a.output)
labels={'ordinary':'cache-56-region-cache-v1','index':'cache-56-index-v1'}
methods={};exits={};source_hashes={};resources={}
def mean_or_none(values):return mean(values) if values else None
def fmt(x,digits=2):return '未观测' if x is None else f'{x:.{digits}f}'
def safe(x):return not x.get('body_collision_steps') and not x.get('falls') and x['status'] not in {'body_collision','fall','wheel_foot_obstacle'}
for method,label in labels.items():
    exit_record=json.loads((r/'logs'/f'{label}.exit.json').read_text())
    if exit_record.get('state')!='finished' or exit_record.get('failure') or exit_record.get('returncode')!=0:raise RuntimeError('Incomplete or invalid '+label)
    rows=json.loads((r/'artifacts'/label/'results.json').read_text());assert len(rows)==56
    source_hashes[method]=json.loads((r/'runs'/label/'source_manifest.json').read_text())
    methods[method]=rows;exits[method]=exit_record
    resource_record=json.loads((r/'artifacts'/label/'resources.json').read_text())
    resources[method]={k:resource_record[k] for k in ['peak_rss_bytes','peak_own_gpu_mib','scope']}
if source_hashes['ordinary']!=source_hashes['index']:raise AssertionError('Paired source snapshots differ')
by_id={method:{x['task_id']:x for x in rows} for method,rows in methods.items()}
assert set(by_id['ordinary'])==set(by_id['index'])
conditions=['static','route_detour','terminal_reselection','appear_remove','all_predicted_goals_blocked']
summary={};compact={};pairs=[];event_audits=[]
for method,rows in methods.items():
    summary[method]={};compact[method]=[]
    for condition in conditions:
        group=[x for x in rows if x['condition']==condition]
        success=[x for x in group if x['endpoint_score']['physical_success'] is True]
        first_recovery=[x['recoveries'][0] for x in group if x['recoveries']]
        summary[method][condition]={'tasks':len(group),'arrivals':len(success),'controller_arrivals':sum(x['arrived'] for x in group),
            'status_counts':dict(Counter(x['status'] for x in group)),
            'safe_non_arrivals':sum(not x['arrived'] and safe(x) for x in group),
            'success_path_mean_m':mean_or_none([x['physical_metrics']['actual_path_m'] for x in success]),
            'body_collision_tasks':sum(x['body_collision_steps']>0 for x in group),
            'wheel_obstacle_tasks':sum(x['status']=='wheel_foot_obstacle' for x in group),'falls':sum(x['falls']>0 for x in group),
            'first_recovery_samples':len(first_recovery),
            'first_recovery_compute_median_ms':median([x['calculation_ms'] for x in first_recovery]) if first_recovery else None,
            'first_recovery_execution_median_s':median([x['execution_s'] for x in first_recovery]) if first_recovery else None,
            'unfinished_recoveries':sum(x.get('unfinished_recovery') is not None for x in group)}
    for x in rows:
        metric=x['physical_metrics'];directory=r/'artifacts'/labels[method]/x['task_id'];case=json.loads((directory/'config.json').read_text())
        actual=metric['applied_dynamic_events'];planned=case.get('events',[])
        trace=[json.loads(line) for line in (directory/'trajectory.jsonl').read_text().splitlines()]
        selected=[(record['time'],record['selected_goal']) for record in trace if record.get('selected_goal') is not None]
        switches=[t for (previous_t,previous),(t,current) in zip(selected,selected[1:]) if current!=previous]
        if any(event.get('geometry_audit')!='authored_collision_box_matches_event' for event in actual):raise AssertionError('Missing collider geometry audit')
        event_audits.append({'method':method,'task':x['task_id'],'planned_events':len(planned),'applied_events':len(actual),
            'all_events_applied':len(actual)==len(planned),'event_geometry':actual})
        compact[method].append({k:x[k] for k in ['task_id','condition','status','arrived','wall_s','body_collision_steps','falls','dangerous_commands_rejected',
            'endpoint_score','compiler_statistics','planning_statistics','recoveries','unfinished_recovery']} |
            {'actual_path_m':metric['actual_path_m'],'root_pose_writes_after_reset':metric['root_pose_writes_after_reset'],
             'margin_violation_observations':metric['measured_envelope_margin_violation_observations'],
             'first_selected_goal':selected[0][1] if selected else None,'last_selected_goal':selected[-1][1] if selected else None,
             'goal_switch_times_s':switches,'post_event_goal_switches':sum(t>=.9 for t in switches)})
for task in by_id['ordinary']:
    o,i=by_id['ordinary'][task],by_id['index'][task]
    pairs.append({'id':task,'condition':o['condition'],'status_equal':o['status']==i['status'],
        'success_equal':o['endpoint_score']['physical_success']==i['endpoint_score']['physical_success'],
        'path_difference_m':i['physical_metrics']['actual_path_m']-o['physical_metrics']['actual_path_m'],
        'endpoint_difference_m':float(np.linalg.norm(np.subtract(i['endpoint_score']['endpoint_xyz'],o['endpoint_score']['endpoint_xyz']))),
        'compiler_counts_equal':all(o['compiler_statistics'][k]==i['compiler_statistics'][k] for k in ['cache_hits','primitive_evaluations','compile_calls','mask_payload_bytes'])})
replay=json.loads(Path(a.replay).read_text()) if a.replay else None
precision_path=r/'artifacts/cache-endpoint-precision-diagnostic-v1.json'
precision_diagnostics=json.loads(precision_path.read_text()) if precision_path.exists() else []
cache_stats={m:{'compile_calls':sum(x['compiler_statistics']['compile_calls'] for x in xs),
    'cache_hits':sum(x['compiler_statistics']['cache_hits'] for x in xs),'primitive_evaluations':sum(x['compiler_statistics']['primitive_evaluations'] for x in xs),
    'peak_mask_bytes_per_task':max(x['compiler_statistics']['mask_payload_bytes'] for x in xs),
    'semantic_compute_total_ms':sum(x['compiler_statistics']['stage_total_ms']['semantic_ms'] for x in xs),
    'whole_region_compute_total_ms':sum(x['compiler_statistics']['stage_total_ms']['total_ms'] for x in xs),
    'selection_total_ms':sum(x['planning_statistics']['selection_total_ms'] for x in xs),
    'planning_total_ms':sum(x['planning_statistics']['planning_total_ms'] for x in xs)} for m,xs in methods.items()}
data={'created':datetime.now(timezone(timedelta(hours=8))).isoformat(),'scoring_protocol':2,
    'annotation_scope':'assistant_reviewed_geometry; not independently human-annotated language benchmark',
    'summary':summary,'cache_statistics':cache_stats,'pairs':pairs,'runs':compact,'event_audits':event_audits,
    'source_snapshots_equal':True,'exits':exits,'resources':resources,'replay_summary':None if replay is None else {k:replay[k] for k in ['scope','cases','repeats','equivalent','summary']},
    'new_api_calls':0,'invalid_retained_runs':['cache-smoke-region-cache-v1','cache-smoke-index-v1']}
data['endpoint_precision_diagnostics']=precision_diagnostics
if replay:
    data['replay_update_diagnostics']={k:sum(x.get(k,0) for x in replay['preparation']) for k in
        ['observations','compile_triggers','effective_free_changes','overlay_changes_without_free_change','entity_change_observations']}
out.mkdir(parents=True,exist_ok=False)
(out/'comparison.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
names={'static':'静态','route_detour':'途中可绕行','terminal_reselection':'原终点封堵，可换终点','appear_remove':'障碍出现后移除','all_predicted_goals_blocked':'设计为全部预测目标封堵'}
same_behavior=all(x['status_equal'] and x['success_equal'] and x['compiler_counts_equal'] and abs(x['path_difference_m'])<1e-9 for x in pairs)
headline='本轮两组存在差异，需结合下面逐项证据判断。'
if same_behavior:
    headline='本轮未观察到索引相对普通区域缓存的额外导航收益：两组路径、终止状态和缓存计数相同。'
    if replay:
        deviations=[abs(i/o-1)*100 for o,i in zip(replay['summary']['region']['total_compile_ms_by_repeat'],replay['summary']['primitive']['total_compile_ms_by_repeat'])]
        headline+=f'三轮区域计算耗时的最大相对差异为{max(deviations):.2f}%，具体方向见后表。这一结论限于本次固定任务。'
text=['# 普通区域缓存与依赖索引：场景1对照','',
    f'**{headline}**','',
    '两方法各24个静态任务与32个动态条件，共112次物理任务。共用同一源代码快照、Mesh、实体、机器人、事件、规划器与控制器；仅改变缓存粒度。没有新调用GPT。','',
    '**标注由助手按用户委托进行几何核验，不是独立人工自然语言真值。以下到达数指在冻结协议下正常、安全地到达AI核验区域。**','',
    '| 条件 | 普通区域缓存 | 依赖索引 |','|---|---:|---:|']
for c in conditions:
    o,i=summary['ordinary'][c],summary['index'][c]
    text.append(f'| {names[c]} | {o["arrivals"]}/{o["tasks"]} | {i["arrivals"]}/{i["tasks"]} |')
text+=['','最后一行是封堵检查，不混入预期可恢复条件的成功率。必须同时查看碰撞、停止原因和实际事件是否生效，不能把不动直接当作安全成功。','',
    f'56对任务中，终止状态相同 {sum(x["status_equal"] for x in pairs)}/56，到达判定相同 {sum(x["success_equal"] for x in pairs)}/56；最大实际终点差 {max(x["endpoint_difference_m"] for x in pairs):.6f} m，最大路径长度差 {max(abs(x["path_difference_m"]) for x in pairs):.6f} m。','',
    '## 缓存本身是否有额外收益','',
    '| 指标 | 普通区域缓存 | 依赖索引 |','|---|---:|---:|']
if precision_diagnostics:
    # Keep frozen polygon scoring unchanged, and disclose independent raw-mesh
    # distance checks separately. Never silently turn post-hoc checks into wins.
    marker=text.index('## 缓存本身是否有额外收益')
    detail=['## 两条边界评分差异','','两组控制器均报告到达48条，冻结多边形评分均合格46条。差异来自下列两个动态任务；静态24条全部合格。两组对应轨迹完全相同。','',
        '| 任务 | 实际点到原始椅子投影/m | 超出标签多边形/mm |','|---|---:|---:|']
    for item in precision_diagnostics:
        detail.append(f'| {item["task"]} | {item["distance_to_raw_mesh_footprint_m"]:.9f} | {item["outside_polygon_m"]*1000:.6f} |')
    detail+=['','两点均满足near关系的0.75m原始距离约束。标签以64段/象限近似圆弧，最大弦差约0.0565mm；上述偏差小于该离散误差。因此这两条属于标注多边形精度与解析距离判定不一致，不能直接解释成导航能力失败。','',
        '本轮保留冻结严格评分（可恢复动态22/24）和原始几何复核结果，未事后放宽边界改写成绩，也不把该差异归于索引。后续应在新评测版本中固定曲线精度/解析边界判定，再对所有方法统一离线重评分。','']
    text[marker:marker]=detail
for key,name in [('compile_calls','区域更新调用次数'),('cache_hits','命中次数'),('primitive_evaluations','原语求值次数'),('peak_mask_bytes_per_task','单任务峰值掩码载荷/字节')]:
    text.append(f'| {name} | {cache_stats["ordinary"][key]} | {cache_stats["index"][key]} |')
text+=['','当前12条指令均为单关系表达式。普通缓存保存整条表达式，原语索引保存该关系，两者可复用的计算很可能相同。这里没有为了展示索引优势临时加入组合关系或实体移动。','']
if replay:
    text+=['同一真实观测重建实际区域更新，交替方法顺序重复3轮；语义、可站立、可达掩码逐次检查一致。以下只比较区域计算，不是全部导航加速。','',
           '| 回放轮次 | 普通缓存累计区域计算/ms | 索引累计区域计算/ms | 索引相对变化 |','|---|---:|---:|---:|']
    for j,(o,i) in enumerate(zip(replay['summary']['region']['total_compile_ms_by_repeat'],replay['summary']['primitive']['total_compile_ms_by_repeat'])):
        text.append(f'| {j+1} | {o:.2f} | {i:.2f} | {(i/o-1)*100:+.2f}% |')
    text+=['','正值表示索引更慢，负值表示索引更快。重复回放不是新的独立场景；接近的耗时不能宣称稳定加速。冷几何计算、热查询及每条任务明细见回放JSON。','']
    diag=data['replay_update_diagnostics']
    text.append(f'更新诊断：{diag["compile_triggers"]} 次区域调用中，{diag["effective_free_changes"]} 次由实际可通行栅格变化触发；另有 {diag["overlay_changes_without_free_change"]} 次仅动态覆盖层变化、最终可通行栅格未变。观测管线生成的实体变化ID次数为 {diag["entity_change_observations"]}。这些是后续公共更新开销的诊断，未在本轮只替某一方法优化。')
    text.append('')
text+=['## 路径、恢复与安全','','| 条件 | 成功任务实际平均路径/m（缓存／索引） |','|---|---:|']
for c in conditions[:4]:
    text.append(f'| {names[c]} | {fmt(summary["ordinary"][c]["success_path_mean_m"],3)}/{fmt(summary["index"][c]["success_path_mean_m"],3)} |')
text+=['',
    '| 条件 | 首次恢复计算中位数/ms（缓存／索引） | 恢复执行中位数/s（缓存／索引） | 有恢复样本数（缓存／索引） |',
    '|---|---:|---:|---:|']
for c in conditions[1:4]:
    o,i=summary['ordinary'][c],summary['index'][c]
    text.append(f'| {names[c]} | {fmt(o["first_recovery_compute_median_ms"])}/{fmt(i["first_recovery_compute_median_ms"])} | {fmt(o["first_recovery_execution_median_s"])}/{fmt(i["first_recovery_execution_median_s"])} | {o["first_recovery_samples"]}/{i["first_recovery_samples"]} |')
for m,name in [('ordinary','普通缓存'),('index','索引')]:
    xs=methods[m];text.append(f'\n{name}：身体碰撞任务 {sum(x["body_collision_steps"]>0 for x in xs)}，轮/足障碍接触终止 {sum(x["status"]=="wheel_foot_obstacle" for x in xs)}，跌倒任务 {sum(x["falls"]>0 for x in xs)}。')
    terminal=[x for x in compact[m] if x['condition']=='terminal_reselection']
    text.append(f'终点封堵条件中，事件出现后观测到终点切换 {sum(x["post_event_goal_switches"]>0 for x in terminal)}/{len(terminal)} 条；该数量只说明发生切换，不单独证明因果收益。')
text+=['','未完成的恢复保留为删失记录，不记成零。单次物理运行的毫秒差异不能支持稳定全系统时延优势。正常轮地接触与保守余量违规另存。','',
    f'事件落地核验：{sum(x["all_events_applied"] for x in event_audits)}/{len(event_audits)} 个任务记录执行了全部预设事件（包含无事件的静态任务）；未执行完事件的任务须结合是否提前结束解释。','',
    '## 耗时与资源','','| 指标 | 普通缓存 | 索引 |','|---|---:|---:|',
    f'| 56条件整轮墙钟/s | {exits["ordinary"]["wall_s"]:.2f} | {exits["index"]["wall_s"]:.2f} |',
    f'| 进程峰值RSS/GiB | {resources["ordinary"]["peak_rss_bytes"]/2**30:.3f} | {resources["index"]["peak_rss_bytes"]/2**30:.3f} |',
    f'| 当前进程GPU记账峰值/MiB | {resources["ordinary"]["peak_own_gpu_mib"]} | {resources["index"]["peak_own_gpu_mib"]} |','',
    '整轮墙钟包含仿真启动和保存日志，不是区域查询耗时；GPU为当前进程计算记账，可能不覆盖图形分配。无新增API调用，费用为0美元。','',
    '## 修复及解释边界','',
    '- 普通区域缓存采用和索引相同的实体版本、参照系、地图与机器人键；同样支持版本失效、全目标重选和重新计算连通性。','- 评分v2要求正常完成，超时刚好位于目标区不算成功。统一实际路径字段；没有标签的任务不再被默认为语义失败。','- 小样本发现动态刚体复用时尺寸未更新，修复后逐事件检查碰撞体世界包围盒。无效v1结果和修复后v2均保留。','- 本轮没有验证移动实体识别、跨查询组合关系复用或跨场景泛化；不能从当前结果推断这些能力有效。','- 原先相对“重复计算区域”的加速，不能直接当作相对普通缓存的创新收益。若强缓存与索引持平，当前机制应作为工程基础保留。','',
    '- 当前仿真采用同步步进，规划计算时物理时间不前进；恢复计算墙钟耗时与执行仿真时延分开报告，不能把它当成有实时计算截止期的机器人验证。',
    '- 本轮固定结构化目标表达式，隔离比较地图查询与缓存；没有测试GPT解析，也不能把成功率解释为自由自然语言理解准确率。',
    '', '## 下一步判断', '',
    '先保留当前强缓存基线。本轮状态、路径和复用次数一致，没有额外导航收益的证据；不应把之前相对重复计算的收益转写为相对缓存的创新。', '',
    '后续可另冻结包含组合关系、连续多目标查询和实体变化的测试集，同时纳入无共享关系的负对照，并给两种方法相同缓存内存上限。比较总冷启动、更新、热查询和存储成本；不能只展示命中次数。子表达式缓存本身属于通用优化，仍须和常规子表达式记忆化对照，不能仅凭实现这一点就声称新颖。', '',
    '若更新诊断显示大量覆盖层变化没有改变实际通行栅格，应先共同修复两方法的冗余连通和重规划触发，再比较依赖机制；不得只给提出的方法去除公共浪费。',
    '', '## 文件','', '- comparison.json：逐任务评分、耗时、路径、缓存和事件几何核验。','- annotation-review/：原始候选、AI核验说明及可编辑GeoJSON。','- 106原始轨迹、接触日志和版本快照保留在项目artifacts、logs、runs中。','']
(out/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')
print(json.dumps({'output':str(out),'summary':summary,'cache_statistics':cache_stats},ensure_ascii=False))
