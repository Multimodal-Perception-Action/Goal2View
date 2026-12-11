"""Build a Chinese readout directly from the audited full recordings."""
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
NAMES={'detour':'本文完整双图（多高度＋Detour）','hov':'HOV-SG 骨架适配',
       'mapg':'MAPG 空间概率','ok_robot':'OK-Robot 站位评分','bim':'BIM 巡检视点（论文重实现）',
       'mt_eqa_224':'MT-EQA 最佳视点（224²）','partnr_shared':'PARTNR 限定候选站位',
       'visible_shortest':'本文可见最短路','rerank_always':'本文总是重排',
       'rerank_conditional':'本文敏感时重排','rerank_margin':'本文余量与绕路权衡'}


def rows(lane,filename):
    with (HERE/lane/filename).open() as stream:
        return list(csv.DictReader(stream))


def run():
    text=['# 同候选导航实验','',
          'HSSD 共 1,248 条类别导航任务，MP3D 共 2,195 条。SR 按全部任务统计。SPL 按初始距离为正且有限的任务统计。每次运行均实际执行 Habitat 动作，并按官方 STOP 与视点测距规则评分。','']
    for lane,methods in [('highest',['hov','detour']),('fixed',list(NAMES)[2:])]:
        t=rows(lane,'full-summary.csv')
        key={(r['method'],r['dataset']):r for r in t}
        fixed=lane=='fixed'
        if fixed:
            text+=['## 固定同一实例与同一双图停靠点','',
                   '各方法只选择终点。候选坐标、起点、执行器、停车规则及评分完全一致。先列外部选点模块，再列本文预先冻结的四个选点策略。PARTNR 在公共点集中运行其 Furniture 目标及遮挡逻辑。BIM 为按论文重实现。官方评分按任务类别的合格视点评定实际 STOP。','']
        else:
            text+=['## 完整类别导航系统','',
                   '可从类别内的多个实例和多高度停靠面中选目标。HOV-SG 骨架行与本文共享全部候选及停车规则，用来比较路线规划。','']
        text+=['| 方法 | HSSD 成功数 | HSSD SR | HSSD SPL | MP3D 成功数 | MP3D SR | MP3D SPL |',
               '|---|---:|---:|---:|---:|---:|---:|']
        for m in methods:
            fields=[NAMES[m]]
            for d in ('hssd','mp3d'):
                v=key[m,d]
                fields += [v['hits']+'/'+v['n'],f"{float(v['sr']):.2%}",f"{float(v['spl']):.4f}"]
            text.append('| '+' | '.join(fields)+' |')
        if fixed:
            text+=['','### 选点与执行的逐级计数','',
                   '| 方法 | HSSD 有合格候选／选中合格点／实际成功 | MP3D 有合格候选／选中合格点／实际成功 |',
                   '|---|---:|---:|']
            for m in methods:
                counts=[' → '.join(key[m,d][k] for k in ('eligible','picked','hits')) for d in ('hssd','mp3d')]
                text.append('| '+' | '.join([NAMES[m]]+counts)+' |')
            text+=['','三个计数分别判定。离散动作可让最终停车格偏离计划终点，选中合格点与最后停车成功可出现双向变化。']
        text+=['','### 预先指定的逐场景配对比较','']
        for x in rows(lane,'full-paired-intervals.csv'):
            f=lambda k:float(x[k])
            text.append(f"- {x['dataset'].upper()}，{NAMES[x['ours']]} 相对 {NAMES[x['other']]}。SR 差 {100*f('sr_delta'):+.2f} 个百分点，按场景重采样的 95% 区间 [{100*f('sr_low'):+.2f}, {100*f('sr_high'):+.2f}]。SPL 差 {f('spl_delta'):+.4f}，区间 [{f('spl_low'):+.4f}, {f('spl_high'):+.4f}]。")
        text.append('')
    text+=['候选生成、控制器来源和逐任务记录格式见 protocol.md。']
    (HERE/'两组全量结果.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

if __name__=='__main__':
    run()
