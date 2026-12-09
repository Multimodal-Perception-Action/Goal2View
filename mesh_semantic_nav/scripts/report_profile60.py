"""Evidence-only summary of frozen query60 profiling and paired CPU timings."""
from pathlib import Path
import argparse, json, statistics as st, hashlib
import xml.etree.ElementTree as ET
import numpy as np

p = argparse.ArgumentParser()
for name in ['baseline-profile', 'optimized-profile', 'paired', 'ablation', 'output']:
    p.add_argument('--' + name, required=True)
a = p.parse_args()
roots = {k: Path(getattr(a, k.replace('-', '_'))) for k in
         ['baseline-profile', 'optimized-profile', 'paired', 'ablation']}
out = Path(a.output); out.mkdir(parents=True, exist_ok=False)
all_runs = {}
tests = {}
for name, root in roots.items():
    status = json.loads((root/'status.json').read_text())
    assert status['state'] == 'finished' and status['failure'] is None, (root, status)
    runs = [json.loads(f.read_text()) for f in sorted((root/'workers').glob('*.json'))]
    assert len(runs) == {'baseline-profile':6, 'optimized-profile':6, 'paired':36, 'ablation':12}[name]
    for d in runs:
        assert len(d['rows']) == 60 and d['all_equal']
        assert d['api_calls'] == d['physics_tasks'] == 0
        assert all(row['cache']['serialized_bytes'] <= d['budget'] for row in d['rows'])
    all_runs[name] = runs
    suite = ET.parse(root/'tests.xml').getroot().find('testsuite')
    tests[name] = dict(suite.attrib)
    assert int(suite.get('failures')) == int(suite.get('errors')) == 0
hashes = {d['inputs_sha256'] for runs in all_runs.values() for d in runs}
refs = {d['reference_sha256'] for runs in all_runs.values() for d in runs}
assert len(hashes) == len(refs) == 1
input_manifests = [json.loads((r/'input_manifest.json').read_text()) for r in roots.values()]
assert all(m == input_manifests[0] for m in input_manifests)
source_manifests = {k:json.loads((v/'source_manifest.json').read_text()) for k,v in roots.items()}
for module in ['query_cache.py','regions.py','geometry.py','bundle.py','types.py']:
    key = 'src/mesh_semantic_nav/' + module
    assert len({m[key] for m in source_manifests.values()}) == 1

methods = ['whole', 'memo', 'dependency']
labels = {'whole':'整区域缓存', 'memo':'普通子表达式缓存', 'dependency':'依赖索引'}
budgets = [262144,1048576]

def total(d): return d['init_ms']+d['query_total_ms']+d['update_total_ms']

def aggregate(runs, warm_ids):
    totals = [total(d) for d in runs]
    warm = [row['query_ms'] for d in runs for row in d['rows'] if row['id'] in warm_ids]
    cold = [sum(row['query_ms'] for row in d['rows'] if row['geometry_evaluations_delta']) for d in runs]
    return {'repeats':len(runs),'mean_total_ms':st.mean(totals),'total_ms':totals,
        'min_total_ms':min(totals),'max_total_ms':max(totals),
        'matched_warm_queries':len(warm_ids),'matched_warm_median_ms':float(np.median(warm)),
        'matched_warm_p95_ms':float(np.percentile(warm,95)),
        'cold_query_total_ms':cold,'init_mean_ms':st.mean(d['init_ms'] for d in runs),
        'geometry_evaluations':[d['rows'][-1]['cache']['geometry_evaluations'] for d in runs],
        'expression_evaluations':[d['rows'][-1]['cache']['expression_evaluations'] for d in runs],
        'cache_hits':[d['rows'][-1]['cache']['semantic_cache_hits'] for d in runs],
        'evictions':[d['rows'][-1]['cache']['evictions'] for d in runs],
        'entries_examined':[d['rows'][-1]['cache']['invalidation_entries_examined'] for d in runs],
        'peak_cache_bytes':max(row['cache']['peak_serialized_bytes'] for d in runs for row in d['rows']),
        'peak_rss_bytes':max(d['peak_process_rss_bytes'] for d in runs),
        'update_mean_ms':st.mean(d['update_total_ms'] for d in runs)}

summary = {}
for budget in budgets:
    subset = [d for d in all_runs['paired'] if d['budget']==budget]
    warm_ids = set.intersection(*({r['id'] for r in d['rows'] if not r['geometry_evaluations_delta']} for d in subset))
    block = {}
    for method in methods:
        block[method] = {}
        for implementation in ['baseline','optimized']:
            runs = sorted((d for d in subset if d['method']==method and d['implementation']==implementation),key=lambda x:x['repeat'])
            assert len(runs)==3 and not any(d['profiled'] for d in runs)
            block[method][implementation] = aggregate(runs,warm_ids)
        old,new = block[method]['baseline'],block[method]['optimized']
        block[method]['mean_reduction_percent'] = (1-new['mean_total_ms']/old['mean_total_ms'])*100
        block[method]['paired_reduction_percent'] = [(1-n/o)*100 for o,n in zip(old['total_ms'],new['total_ms'])]
    summary[str(budget)] = block

groups = {
    'geometry':['geometry_projection','mesh_extract','geometry_dispatch'],
    'semantic_predicates':['semantic_predicates'],
    'cache_maintenance':['cache_lookup','cache_insert_accounting','cache_serialization','cache_delete','cache_encode','cache_decode'],
    'key_build':['key_build'], 'invalidation_scan':['invalidation_scan'],
    'other':['compile_other','update_other']}
profiles = []
for phase in ['baseline-profile','optimized-profile']:
    for d in all_runs[phase]:
        stages = {g:sum(d['stages'].get(s,{}).get('exclusive_ms',0) for s in names) for g,names in groups.items()}
        accounted = sum(stages.values())
        assert abs(accounted-d['query_total_ms']-d['update_total_ms']) < 25
        profiles.append({'implementation':d['implementation'],'budget':d['budget'],'method':d['method'],
                         'exclusive_ms':stages, 'geometry_percent':stages['geometry']/accounted*100,
                         'raw_stages':d['stages']})
ablations = [{'method':d['method'],'budget':d['budget'],'optimization':d['optimization'],
    'total_ms':total(d),'geometry_evaluations':d['rows'][-1]['cache']['geometry_evaluations'],
    'evictions':d['rows'][-1]['cache']['evictions'],
    'peak_cache_bytes':max(r['cache']['peak_serialized_bytes'] for r in d['rows'])} for d in all_runs['ablation']]
data = {'status':'complete','query_count':60,'query_executions':sum(len(r)*60 for r in all_runs.values()),
        'timed_paired_query_executions':2160,'all_masks_equal':True,'all_budgets_respected':True,
        'query_sha256':next(iter(hashes)),'reference_sha256':next(iter(refs)),
        'paired_summary':summary,'exclusive_profiles':profiles,'ablations':ablations,'tests':tests,
        'input_manifest':input_manifests[0], 'source_manifests':source_manifests,
        'api_calls':0,'physics_tasks':0,
        'scope':'one scene; fixed 60 structured queries; two offline entity revisions; cache-module comparison only'}
(out/'summary.json').write_text(json.dumps(data,indent=2),encoding='utf-8')

lines = ['# 固定60条查询：缓存耗时拆分与公共优化', '', '日期：2026-11-13。执行位置：106（huanglab）。', '',
 '## 结论边界', '',
 '这轮测量精细几何投影、语义谓词、缓存维护和失效扫描；不重跑物理导航，不调用GPT，不改评分标准。'
 '查询、地图、机器人、两次实体平移、栅格及无缓存参考与上一轮一致，输入逐文件哈希核对通过。', '',
 '索引与普通子表达式缓存复用同一批原语。反向索引只缩小失效时检索的范围，不省去新几何投影。'
 '下面的公共优化同时提供给三种方法；其收益不能算作依赖索引独有的创新。', '',
 '## 1. 原版瓶颈拆分', '',
 '下表为带计时探针的独立诊断，每个单元格单位毫秒。使用嵌套排他计时，避免把几何计算重复算入缓存或语义计算。'
 '初始化另计；主性能结论使用后面的无探针配对运行。', '',
 '|预算|方法|几何计算|语义谓词|缓存维护|键构建|失效扫描|其他|几何占比|',
 '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for d in profiles:
    if d['implementation']!='baseline':continue
    s=d['exclusive_ms']
    lines.append(f'|{d["budget"]//1024} KiB|{labels[d["method"]]}|'+ '|'.join(f'{s[g]:.3f}' for g in groups)+f'|{d["geometry_percent"]:.1f}%|')
lines += ['', '固定查询只包含两次实体修改；缓存条目规模有限，失效扫描本身很短。'
          '256 KiB下，子表达式缓存因保存更多掩码而挤出几何条目，原版几何计算12次，整区域缓存10次。'
          '这两次额外投影的成本远大于反向索引省下的扫描时间。', '',
 '## 2. 共同优化及正确性', '',
 '- 布尔掩码无损位打包：每格1 bit，读取时还原原始形状。未改变几何投影、关系公式、栅格、区域边界或浮点精度。',
 '- 条目单次编码、精确增量字节记账：几何仍为原WKB；记录键、依赖、LRU顺序及反向索引均计入独立帧格式。'
 '插入/删除按真实记录长度更新字节数，避免反复编码整套几何与掩码。',
 '- 每条查询后在计时外独立实际序列化，核对增量账本完全相等且不超预算；维护所需的编码与解码仍计入查询耗时。',
 '- 未在预算外保留解码的掩码或几何缓存。进程RSS单独报告，不能把查询缓存预算当成整张地图或进程的内存。',
 '- 原查询编译器、几何代码和关系公式保持原文件哈希；新增优化类是独立可选实现，未切换现有物理导航后端。', '',
 '## 3. 优化前后配对重跑', '',
 '每档预算×三方法×优化前后×三次独立进程，轮换方法及新旧顺序。总耗时=初始化+60次查询+两次缓存失效更新。'
 '地图变换与公共栅格准备、独立正确性核验不计入缓存模块耗时；原始工作进程JSON另含外部地图变换时间。', '',
 '|预算|方法|优化前平均秒|优化后平均秒|平均耗时下降|配对下降范围|',
 '|---|---|---:|---:|---:|---:|']
for budget in budgets:
    for method in methods:
        d=summary[str(budget)][method];old=d['baseline'];new=d['optimized'];v=d['paired_reduction_percent']
        lines.append(f'|{budget//1024} KiB|{labels[method]}|{old["mean_total_ms"]/1000:.3f}|{new["mean_total_ms"]/1000:.3f}|{d["mean_reduction_percent"]:.2f}%|{min(v):.2f}%～{max(v):.2f}%|')
lines += ['', '总时间含昂贵冷查询；服务器共享负载仍会波动，3次重复不足以给出跨场景显著性结论。负数表示变慢。', '',
 '## 4. 相同热查询、内存与工作量', '',
 '热查询取每档预算下所有方法及新旧版本都没有新几何投影的查询ID交集，避免因冷热分类不同而挑选有利样本。'
 'P95汇总这组相同ID的三次测量；它不代表整轮60条查询P95。', '',
 '|预算|方法|版本|共同热查询数|热查询P95毫秒|峰值缓存KiB|峰值RSS MiB|几何计算次数|淘汰次数|失效检查条目|',
 '|---|---|---|---:|---:|---:|---:|---|---|---|']
for budget in budgets:
    for method in methods:
        for impl in ['baseline','optimized']:
            d=summary[str(budget)][method][impl]
            lines.append(f'|{budget//1024} KiB|{labels[method]}|{impl}|{d["matched_warm_queries"]}|{d["matched_warm_p95_ms"]:.3f}|{d["peak_cache_bytes"]/1024:.2f}|{d["peak_rss_bytes"]/2**20:.2f}|{d["geometry_evaluations"]}|{d["evictions"]}|{d["entries_examined"]}|')
lines += ['', 'RSS包含输入Mesh、参考答案数组、Python对象与GEOS工作空间。缓存压紧并不保证RSS同步下降。'
          '新旧采用不同的无损序列化格式，因此存储数字是实际表示成本，不是同一对象的估算尺寸。', '',
 '## 5. 优化后诊断与消融', '',
 '|预算|方法|几何计算毫秒|缓存维护毫秒|失效扫描毫秒|', '|---|---|---:|---:|---:|']
for d in profiles:
    if d['implementation']!='optimized':continue
    s=d['exclusive_ms']
    lines.append(f'|{d["budget"]//1024} KiB|{labels[d["method"]]}|{s["geometry"]:.3f}|{s["cache_maintenance"]:.3f}|{s["invalidation_scan"]:.3f}|')
lines += ['', '消融均采用相同的新条目帧格式：accounting关闭位打包；packing关闭增量记账、恢复全缓存序列化测长。'
 '每格仅一次，因此用于核对缓存行为和计算次数，不用于宣称细微计时差异显著。', '',
 '|预算|方法|保留优化|总秒|几何次数|淘汰次数|峰值缓存KiB|', '|---|---|---|---:|---:|---:|---:|']
for d in ablations:
    lines.append(f'|{d["budget"]//1024} KiB|{labels[d["method"]]}|{d["optimization"]}|{d["total_ms"]/1000:.3f}|{d["geometry_evaluations"]}|{d["evictions"]}|{d["peak_cache_bytes"]/1024:.2f}|')
lines += ['', '## 6. 验收与解释', '',
 f'- 总计{data["query_executions"]}次查询执行（其中2160次用于无探针配对计时），语义/可站立/可达三层掩码全部逐格一致；空区域和不可达查询均保留。',
 f'- 固定查询SHA256：`{data["query_sha256"]}`。参考结果只是实现一致性参考，不是人工语义标注。',
 '- 增量记账经随机插入、命中、更新、失效、淘汰测试，与每次真实序列化完全一致；覆盖孔洞、线几何、非8倍数掩码、过大条目和原地修改隔离。',
 '- 与旧实验相比，本轮不增加导航成功样本，不改变评分，不消耗API费用。原先代码及所有输出目录均保留。',
 '- 不能从“扫描更少”直接推出“总耗时明显更短”。本工作负载中，几何复用和缓存占用比失效扫描更影响性能。'
 '若优化后索引与普通子表达式缓存仍接近，应如实报告公共工程改善，不能包装成索引独有贡献。', '',
 '## 7. 可追溯记录', '',
 '所有原始JSON保存单查询耗时、模块计时、缓存统计、RSS、输入哈希、机器负载、CPU亲和性及Python版本。'
 '各运行目录还有源文件哈希、输入文件哈希、测试XML、逐进程日志和状态文件。', '']
for key,root in roots.items(): lines.append(f'- {key}: `{root}`；测试通过{tests[key]["tests"]}项。')
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'output':str(out),'queries':data['query_executions'],'all_equal':True}))
