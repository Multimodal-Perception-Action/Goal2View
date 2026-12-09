"""Summarize completed, source-backed CPU experiments without overwriting runs."""
from pathlib import Path
from statistics import mean,median
import argparse,json,hashlib
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--update-run');p.add_argument('--output',required=True);a=p.parse_args()
run=Path(a.run);out=Path(a.output)
status=json.loads((run/'status.json').read_text());assert status['state']=='finished',status
update_run=Path(a.update_run) if a.update_run else None
if update_run:
    validation=json.loads((update_run/'status.json').read_text());assert validation['state']=='finished' and not validation.get('failure'),validation
    previous=json.loads((run/'source_manifest.json').read_text());current=json.loads((update_run/'source_manifest.json').read_text())
    required=['src/mesh_semantic_nav/'+x+'.py' for x in ['query_cache','regions','geometry','scoring_geometry','evaluation','bundle','types']]
    required+=['scripts/'+x+'.py' for x in ['benchmark_query60_worker','prepare_query60','rescore_existing_v3']]
    assert all(previous[k]==current[k] for k in required),'Query/scoring implementation changed; cannot reuse old results'
    if status.get('failure'):assert 'replay_effective_updates.py' in status['failure'],'Unexpected unvalidated pipeline failure'
else:
    assert not status.get('failure'),status
    validation=None
workers=[json.loads(p.read_text()) for p in sorted((run/'workers').glob('*.json'))];assert len(workers)==18
replay=json.loads(((update_run/'replay/result.json') if update_run else (run/'update-replay/result.json')).read_text());assert replay['exact_equal'] and replay['tasks']==56
scoring=json.loads((run/'rescoring/summary.json').read_text());prep=json.loads((run/'inputs/preparation.json').read_text())
methods=['whole','memo','dependency'];names={'whole':'整区域缓存','memo':'普通子表达式缓存','dependency':'依赖索引'};aggregate={}
for budget in [262144,1048576]:
    aggregate[str(budget)]={}
    for method in methods:
        series=[w for w in workers if w['method']==method and w['budget']==budget];assert len(series)==3
        assert all(w['all_equal'] and len(w['rows'])==60 and all(r['exact_equal'] and r['cache']['serialized_bytes']<=budget for r in w['rows']) for w in series)
        totals=[w['init_ms']+w['query_total_ms']+w['update_total_ms'] for w in series]
        cold=[sum(r['query_ms'] for r in w['rows'] if r['geometry_evaluations_delta']) for w in series]
        warm=[sum(r['query_ms'] for r in w['rows'] if not r['geometry_evaluations_delta']) for w in series]
        warm_p95=[float(np.percentile([r['query_ms'] for r in w['rows'] if not r['geometry_evaluations_delta']],95)) for w in series]
        ends=[w['rows'][-1]['cache'] for w in series]
        counts={k:[v[k] for v in ends] for k in ['geometry_evaluations','expression_evaluations','semantic_cache_hits','evictions','invalidation_entries_examined','invalidated_entries']}
        groups={g:{'mean_total_ms':mean(sum(r['query_ms'] for r in w['rows'] if r['group']==g) for w in series),
                   'median_p95_ms':median(float(np.percentile([r['query_ms'] for r in w['rows'] if r['group']==g],95)) for w in series)} for g in ['single','composite','update']}
        aggregate[str(budget)][method]={'module_total_ms':totals,'mean_module_ms':mean(totals),'min_module_ms':min(totals),'max_module_ms':max(totals),
            'cold_geometry_query_ms':cold,'warm_geometry_query_ms':warm,'median_warm_p95_ms':median(warm_p95),
            'mean_invalidation_ms':mean(w['update_total_ms'] for w in series),'mean_init_ms':mean(w['init_ms'] for w in series),
            'peak_cache_bytes':max(e['peak_serialized_bytes'] for e in ends),'peak_process_rss_bytes':max(w['peak_process_rss_bytes'] for w in series),
            'counts_by_repeat':counts,'groups':groups,'repeats':3}
data={'validation_status':'complete','scope':'CPU scoring/query/update replay only; no new physics or API calls','queries':60,'query_executions':1080,
      'all_query_masks_equal':True,'all_query_budgets_respected':True,'scoring':scoring,'query_summary':aggregate,
      'replay_summary':replay['summary'],'input_preparation':prep,'pipeline_v1':status,'update_validation_v2':validation,'api_calls':0}
out.mkdir(parents=True,exist_ok=False);(out/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
text=['# 评分修正、公共更新优化与60查询三方对照','',
    '本轮只使用已有场景和轨迹进行CPU实验，没有新物理任务，没有新增API调用。旧代码、评分与轨迹保留。','',
    '## 1. 评分协议v3：修复圆弧近似，不改变导航结果','',
    '对两组全部112条已有轨迹统一重评分。near等曲线边界改用源Mesh投影的解析距离，不增加容差；方向、between、end_near、组合条件同样采用公开的连续几何约定。正常完成、安全与楼层要求不变。标注仍为AI核验的工程协议，不是独立人工语言真值。','',
    '| 条件（每种方法） | v2 | v3 |','|---|---:|---:|']
for name,key in [('静态','static'),('可绕行','route_detour'),('终点重选','terminal_reselection'),('出现后移除','appear_remove'),('全部预测目标封堵','all_predicted_goals_blocked')]:
    o=scoring['summary']['region-cache'][key];i=scoring['summary']['index'][key];assert o==i
    text.append(f'| {name} | {o["v2_success"]}/{o["tasks"]} | {o["v3_success"]}/{o["tasks"]} |')
text+=['','两种方法变化完全相同。可恢复动态22/24→24/24属于口径修正，不是算法提升；封堵任务不混入可恢复成功率。所有重评行保存原评分、轨迹与配置哈希。','',
    '## 2. 公共更新优化：两种方法使用同一判断','',
    '传感器与安全检查继续执行。仅当最终可通行栅格、语义上下文和起点连通分量没有变化时复用目标区域；终点重选还检查起点格，避免机器人移动后复用错误的最近终点。空路线、首次规划及必须恢复的情况继续处理。','',
    '| 方法/更新方式 | 区域计算次数 | 规划次数 | 区域+判断+规划/s |','|---|---:|---:|---:|']
for method,label in [('region','整区域缓存'),('primitive','原依赖索引')]:
    for policy,tag in [('overlay','原更新'),('effective','有效更新')]:
        s=replay['summary'][method+'_'+policy]
        text.append(f'| {label}·{tag} | {s["region_calls"]} | {s["plan_calls"]} | {s["total_measured_ms"]/1000:.3f} |')
for method,label in [('region','整区域缓存'),('primitive','依赖索引')]:
    old,new=replay['summary'][method+'_overlay'],replay['summary'][method+'_effective']
    text.append(f'\n{label}：少做{old["region_calls"]-new["region_calls"]}次区域计算、{old["plan_calls"]-new["plan_calls"]}次规划；本轮累计计算耗时变化{(new["total_measured_ms"]/old["total_measured_ms"]-1)*100:+.2f}%。')
text+=['','调用次数减少不等于总耗时稳定下降。新上下文/连通判断的成本已计入，两个缓存条件的时间变化方向不同，因此本轮不宣称稳定整体加速。']
text+=['','56条真实观测记录逐时刻检查：语义、可站立、可达区域完全一致；记录规划点的终点与完整格子路线一致，并与原物理日志的目标选择核对。计时包含新判断的开销。','',
    '初次优化回放在dynamic_04_terminal_reselection发现一次旧路线起点不一致：后退期间地图更新未实际触发规划，下一帧又没有新的覆盖变化。修复为“待规划状态持续到规划完成”，并在路线复用时独立核对起点。新增回归测试、先重验该任务，再重验完整56条。初次失败和诊断均保留，查询/评分代码经哈希确认未变，因此未重复其1080次查询。','',
    '这是单轮配对的计算回放，不能据此宣称新的物理成功率或稳定的机器人恢复时延收益。公共优化适用于两种缓存，不记作依赖索引独有贡献。','',
    '## 3. 固定查询与强对照','',
    '- 20条单关系、20条组合关系、20条地图更新后查询，共60条。更新组包含相关与无关查询，各10条；地图有两次明确的实体平移。',
    '- 两档缓存预算：256 KiB、1 MiB。每档三种方法各用新进程重复3次，方法顺序轮换，共1080次查询。',
    '- 51条语义区域非空，50条存在可达区域；空区域与不可达情况全部保留，未按结果筛选。',
    '- 三种方法共用同一个几何求值实现。整区域缓存复用完整表达式；普通子表达式缓存也选择性失效，不清空全缓存；依赖索引增加反向关联查找。',
    '- 统一LRU，预算计入几何、掩码、键、依赖元数据、反向索引与顺序的实际未压缩序列化字节；入库检查、序列化与淘汰开销均计时。',
    '- 预算约束的是查询缓存，不是完整Mesh地图；输入Mesh/栅格、计时日志及瞬时工作空间另列。进程RSS包括原始地图、验证数组和GEOS，不能当作缓存内存。',
    '- 实体变化是离线提供的地图版本输入，不代表已实现传感器物体追踪；预计算的占据栅格对所有方法相同。','',
    '**所有方法的语义/可站立/可达掩码均与无缓存参考完全一致，所有缓存均未超预算。该参考用于实现一致性，不是独立语义标注。**','',
    '| 预算 | 方法 | 模块总时间均值/s（范围） | 峰值缓存/KiB | 进程峰值RSS/MiB | 热几何查询P95/ms |','|---|---|---:|---:|---:|---:|']
for budget,series in aggregate.items():
    for method,s in series.items():
        text.append(f'| {int(budget)//1024} KiB | {names[method]} | {s["mean_module_ms"]/1000:.3f}（{s["min_module_ms"]/1000:.3f}–{s["max_module_ms"]/1000:.3f}） | {s["peak_cache_bytes"]/1024:.2f} | {s["peak_process_rss_bytes"]/2**20:.1f} | {s["median_warm_p95_ms"]:.3f} |')
text+=['','模块总时间=初始化+查询+缓存失效；查询包括首次/重算几何及缓存维护。“热几何”指本次没有重新计算几何，可包含新的语义组合计算；P95先按每次重复计算，再取三次中位数。重复不等于独立场景。','',
    '| 预算 | 方法 | 表达式求值次数 | 语义缓存命中 | 失效检查条目 | 两次失效总耗时均值/ms |','|---|---|---:|---:|---:|---:|']
for budget,series in aggregate.items():
    for method,s in series.items():
        counts=s['counts_by_repeat']
        def count(k):
            v=counts[k];return str(v[0]) if len(set(v))==1 else '/'.join(map(str,v))
        text.append(f'| {int(budget)//1024} KiB | {names[method]} | {count("expression_evaluations")} | {count("semantic_cache_hits")} | {count("invalidation_entries_examined")} | {s["mean_invalidation_ms"]:.4f} |')
text+=['','反向索引减少的是失效元数据检查；相同的子表达式复用也由普通记忆化缓存实现。首次几何耗时与调度噪声不能直接归因于依赖机制，需结合热查询、复用次数和失效耗时判断。','',
    '## 4. 结论与限制','',
    '评分精度已修正，公共更新优化已完成同观测一致性核验。三方对照用于筛查机制，不能仅以减少检查条目或增加命中次数宣称研究创新；还需同时考虑总耗时和同预算内的几何保留。',
    '反向索引的失效维护收益必须与额外存储和入库成本一起报告，不能把通用的反向关联数据结构本身当成已证实的研究创新。',
    '本轮仅一个场景、两次受控地图修订、三次进程重复。没有扩大物理实验，没有评测GPT解析、传感器识别实体移动、定位漂移或跨场景泛化。',
    '', '## 证据与运行','',
    '- `summary.json`：汇总与各组指标；`workers/`：18份逐查询记录。','- `rescoring/`：v3协议及112条逐轨迹评分，原v2结果未覆盖。',
    '- `inputs/`：冻结查询清单、哈希、栅格及无缓存参考。','- `update-validation/replay/`：修复后56条观测回放的逐任务计数、耗时、一致性检查。',
    '- `update-validation/tests.xml`、`logs/`、`source_manifest.json`：测试、阶段日志与冻结源码；v1失败状态单独保留。','']
position=text.index('## 4. 结论与限制')+2
conclusions=[]
for budget,series in aggregate.items():
    winner=min(methods,key=lambda m:series[m]['mean_module_ms'])
    ratio=series['dependency']['mean_module_ms']/series[winner]['mean_module_ms']-1
    conclusions.append(f'- {int(budget)//1024} KiB：本轮平均模块耗时最低的是{names[winner]}；依赖索引相对它的耗时差为{ratio*100:+.2f}%。')
same_reuse=all(series['memo']['counts_by_repeat']['expression_evaluations']==series['dependency']['counts_by_repeat']['expression_evaluations'] and
    series['memo']['counts_by_repeat']['semantic_cache_hits']==series['dependency']['counts_by_repeat']['semantic_cache_hits'] for series in aggregate.values())
if same_reuse:conclusions.append('- 两档预算下，依赖索引与普通子表达式缓存的求值次数、命中次数都相同，没有额外语义计算复用的证据。')
if any(min(methods,key=lambda m:s[m]['mean_module_ms'])!='dependency' for s in aggregate.values()):
    conclusions.append('- 当前没有证据表明依赖索引相对全部强对照具有跨预算优势；这是本轮单场景筛查结论，不等于证明任何规模都不可能获益。')
conclusions.append('')
text[position:position]=conclusions
(out/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')
print(json.dumps({'output':str(out),'queries':1080,'all_equal':True,'replay':replay['summary']},ensure_ascii=False))
