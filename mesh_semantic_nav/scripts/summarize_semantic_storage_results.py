"""Read-only aggregation of the three frozen 106 offline-storage runs."""
from pathlib import Path
import argparse,json,csv,hashlib

p=argparse.ArgumentParser()
p.add_argument('--root',required=True);p.add_argument('--output',required=True)
a=p.parse_args();root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
scenes={};all_rows=[];timings={};provenance={}
for name in ['scene1','scene2','scene3']:
    path=root/f'artifacts/semantic-storage-{name}-v2-20261113'
    status=json.loads((path/'status.json').read_text())
    assert status['state']=='finished' and status['failure'] is None,(name,status)
    results=json.loads((path/'results.json').read_text())
    inputs=json.loads((path/'inputs.json').read_text())
    assert len(results['compressions'])==len(results['summary'])==16
    assert len(results['rows'])==inputs['resolved_intents']*16
    assert results['api_calls']==results['physics_tasks']==0
    assert all(c.get('bytes',0)<=c['budget'] and c.get('false_free_cells',0)==0 for c in results['compressions'])
    assert len({c['full_bytes'] for c in results['compressions']})==1
    # The 100% encoding is lossless and must exactly match the original query
    # compiler. Empty masks may have undefined precision but IoU must be one.
    for row in results['rows']:
        if row['ratio']!=1.:continue
        assert row['status']=='evaluated',(name,row)
        for condition in row['conditions'].values():
            if 'region' not in condition:continue
            assert all(m['iou']==1. for m in condition['region'].values()),(name,row['id'])
    scenes[name]={'summary':results['summary'],'compressions':results['compressions'],'inputs':inputs,'status':status}
    for row in results['rows']:all_rows.append(dict(row,scene=name))
    timings[name]={k:results[k] for k in ['metadata_build_ms','terminal_grounding_ms','route_prior_ms','detour_prior_ms','connectivity_prior_ms']}
    provenance[name]={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [path/'results.json',path/'inputs.json',path/'status.json']}

methods=['geometry','route','connectivity','route_detour'];labels={'geometry':'几何优先','route':'普通路线','connectivity':'连通保持','route_detour':'路线+绕行'}
pooled=[]
for ratio in [1.,.5,.25,.125]:
    for method in methods:
        selected=[s for scene in scenes.values() for s in scene['summary'] if s['ratio']==ratio and s['strategy']==method]
        row={'ratio':ratio,'method':method,'scenes':len(selected),'tasks':sum(s['tasks'] for s in selected),
             'infeasible_or_query_failures':sum(s['infeasible_or_query_failures'] for s in selected)}
        for condition in ['static','obstacle']:
            for key in ['full_map_reachable_tasks','valid_plans_retained','invalid_goal_selections',
                        'full_map_unreachable_tasks','protocol_silver_reachable_tasks','protocol_silver_valid_plans']:
                row[condition+'_'+key]=sum(s[condition].get(key,0) for s in selected)
        pooled.append(row)
summary={'status':'complete','scenes':scenes,'pooled':pooled,'timings':timings,'provenance':provenance,
    'independent_intents':sum(v['inputs']['independent_intents_selected'] for v in scenes.values()),
    'resolved_intents':sum(v['inputs']['resolved_intents'] for v in scenes.values()),
    'excluded_negative_or_ambiguous':sum(v['inputs']['negative_or_ambiguous'] for v in scenes.values()),
    'policy_configurations':48,'task_policy_evaluations':len(all_rows),'all_budgets_respected':True,
    'all_free_space_false_positives_zero':True,'all_full_budget_masks_exact':True,
    'api_calls':0,'physics_tasks':0,'reference_kind':'full-map fidelity plus independent protocol silver, human review pending'}
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'task_rows.json').write_text(json.dumps(all_rows,ensure_ascii=False,indent=2),encoding='utf-8')
with (out/'pooled.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(pooled[0]));w.writeheader();w.writerows(pooled)
lines=['# 三场景离线语义地图存储实验', '',
 '日期：2026-11-13。106执行。完整策略地图预算；未调用API、未运行物理仿真。', '',
 f'共{summary["independent_intents"]}个独立意图，{summary["resolved_intents"]}个可解析正例，'
 f'{summary["excluded_negative_or_ambiguous"]}个歧义/缺失例单列。48个地图配置，{len(all_rows)}次目标—地图评估。', '',
 '**以下是离线可达与目标保持，不是机器人实际到达率。** 相同标准表达式固定实体ID，尚未重测压缩后的关系指代排序。'
 '语义区域的两套评价分别为完整地图一致性、独立协议化银标；银标未经独立人工复核。', '',
 '## 汇总', '', '|预算|策略|静态有效计划保留|受阻后有效计划保留|静态错误目标选择|受阻错误目标选择|',
 '|---|---|---:|---:|---:|---:|']
for r in pooled:
    lines.append(f'|{r["ratio"]:.1%}|{labels[r["method"]]}|{r["static_valid_plans_retained"]}/{r["static_full_map_reachable_tasks"]}|'
                 f'{r["obstacle_valid_plans_retained"]}/{r["obstacle_full_map_reachable_tasks"]}|'
                 f'{r["static_invalid_goal_selections"]}|{r["obstacle_invalid_goal_selections"]}|')
lines+=['', '分母来自固定完整地图可达任务。预算不可行和查询失败仍留在分母；真实无路、路径过短而未生成事件的任务不混入可恢复分母。', '',
 '所有编码均未产生false-free格；错误目标选择表示压缩后的语义近似使所选终点不满足完整地图目标，不等于物理碰撞。', '',
 '## 按独立协议银标核验', '', '|预算|策略|静态银标有效计划|受阻银标有效计划|', '|---|---|---:|---:|']
for r in pooled:
    lines.append(f'|{r["ratio"]:.1%}|{labels[r["method"]]}|{r["static_protocol_silver_valid_plans"]}/{r["static_protocol_silver_reachable_tasks"]}|'
                 f'{r["obstacle_protocol_silver_valid_plans"]}/{r["obstacle_protocol_silver_reachable_tasks"]}|')
lines+=['', '## 场景与存储', '', '|场景|完整地图字节|解析正例|歧义/缺失|作业秒|', '|---|---:|---:|---:|---:|']
for name,s in scenes.items():
    lines.append(f'|{name}|{s["compressions"][0]["full_bytes"]}|{s["inputs"]["resolved_intents"]}|'
                 f'{s["inputs"]["negative_or_ambiguous"]}|{s["status"]["wall_s"]:.1f}|')
lines+=['', '三场景最多两个CPU作业并行，OMP/BLAS均限2线程。耗时是本轮描述性记录，不是独占机器的稳定速度比较。'
 '原始JSON区分公共几何构建、目标预计算、常规路径、绕行搜索、连通先验、压缩、加载、查询与规划。', '',
 '## 解释限制', '',
 '- 常规路线与路线+绕行共享常规优先区；若各预算都保留全部通行细节，绕行额外信息不会自然带来可达提升。',
 '- 需要分别检查通行栅格损失和语义足迹近似，不能把终点变化全部归因于通道保持。',
 '- 连通保持对照使用tile内部连通分量、真实portal边、割点/桥及最小细块terminal骨架，不读取冻结障碍。',
 '- 100%预算与原完整地图三个区域掩码完全一致；所有文件真实字节均未超预算。',
 '- 本轮为3场景小试；没有重复控制器轨迹，不证明物理恢复时延、碰撞率或论文级跨场景显著性。', '',
 '## 逐场景结果', '']
for name,s in scenes.items():
    lines += [f'### {name}', '', '|预算|策略|静态保留|受阻保留|失败/不可行|实际字节|', '|---|---|---:|---:|---:|---:|']
    for row in s['summary']:
        lines.append(f'|{row["ratio"]:.1%}|{labels[row["strategy"]]}|'
            f'{row["static"]["valid_plans_retained"]}/{row["static"]["full_map_reachable_tasks"]}|'
            f'{row["obstacle"]["valid_plans_retained"]}/{row["obstacle"]["full_map_reachable_tasks"]}|'
            f'{row["infeasible_or_query_failures"]}|{row["bytes"]}|')
    lines.append('')
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'output':str(out),'evaluations':len(all_rows),'policies':48,'no_api_or_physics':True}))
