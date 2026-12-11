from pathlib import Path
import json

out=Path(__file__).resolve().parent/'results'
full=json.loads((out/'full.json').read_text())
pilot=json.loads((out/'pilot.json').read_text())
effects=json.loads((out/'contrasts.json').read_text())
names={'neither':'两项全关','views':'仅可观察性选点','recovery':'仅停滞恢复','both':'两项都开'}
labels={'selection_without_recovery':'恢复关，开启选点','selection_with_recovery':'恢复开，开启选点',
        'recovery_without_selection':'选点关，开启恢复','recovery_with_selection':'选点开，开启恢复',
        'interaction':'交互项（差上加差）'}
lines=['# 新版可观察性选点与停滞恢复的配对全量消融','',
       '106 上对每组分别执行 HSSD 1,248 条、MP3D 2,195 条，四组共 13,772 条轨迹。每套的 12 条先导任务计入全集一次。每个任务四组的起点、类别和候选哈希一致；完整版的动作与位姿逐条对齐冻结版。','']
for title,table in [('全量',full),('先导',pilot)]:
    lines += ['## '+title,'','| 选点与恢复 | HSSD 成功数 | SR | SPL | MP3D 成功数 | SR | SPL |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for a,label in names.items():
        cols=[label]
        for ds in ('hssd','mp3d'):
            r=table[ds][a]
            cols.extend([f"{r['hits']}/{r['n']}",f"{r['sr']:.2f}%",f"{r['spl']:.4f}"])
        lines.append('| '+' | '.join(cols)+' |')
    lines.append('')
lines += ['## 原任务配对差','',
          '每行在固定另一开关的条件下比较两组。SR 单位是百分点。交互项为“两项全开－仅恢复－仅选点＋两项全关”。区间按建筑有放回重采样 10,000 次，保留每次重采样中的任务权重。','',
          '| 数据集 | 对照 | 净增成功数 | 挽回 / 新丢 | ΔSR [95% 区间] | ΔSPL [95% 区间] |',
          '|---|---|---:|---:|---:|---:|']
for r in effects:
    ci1=r['sr_ci'];ci2=r['spl_ci']
    flips='—' if r['rescued'] is None else f"{r['rescued']} / {r['lost']}"
    lines.append(f"| {r['dataset'].upper()} | {labels[r['contrast']]} | {r['net_hits']:+d} | {flips} | {r['sr_pp']:+.2f} [{ci1[0]:+.2f}, {ci1[1]:+.2f}] | {r['spl_delta']:+.4f} [{ci2[0]:+.4f}, {ci2[1]:+.4f}] |")
lines += ['', '两套验证集参与过失败诊断。比较使用 Habitat 原 STOP 评分，HSSD 的全量 SPL 有效分母为 1,217，MP3D 为 2,195。完整的逐任务分数和站位池哈希见 [配对记录](full-paired.csv)。']
(out/'四组消融结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
