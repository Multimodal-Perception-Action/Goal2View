import csv
import hashlib
import json
import tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=ROOT/'results'
def rows(name):
    with (P/name).open() as f:return list(csv.DictReader(f))
def main():
    audit=rows('method-stop-summary.csv')
    assert sum(int(r['abort_replays']) for r in audit)==1256
    orig=rows('summary.csv')
    names={'ours':'本文多高度双图','partnr':'PARTNR 家具技能适配','mt_eqa':'MT-EQA 最佳视点专家适配','ok_robot':'OK-Robot 几何站位适配','habitat_snap':'Habitat 最近吸附点'}
    lines=['# 独立导航的全量对照与停车判定','','四个独立对照均在 HSSD 与 MP3D 各通过 12 条小样本，再执行全部 1,248 / 2,195 条。三篇论文的适配覆盖 PARTNR、MT-EQA 和 OK-Robot，另设 Habitat 几何基线。本轮新执行 13,772 条轨迹；本文最高版引用封存的 3,443 条轨迹并复核起点、类别、实际路径和原评分。','','## 原 Habitat 评分','']
    for tag,values in [('original',orig),('arrived',audit)]:
        if tag=='arrived':
            lines+=['','## 仅由方法判定到点后发出的 STOP','',
                    '部分轨迹中，跟随器在异常或耗尽候选时发出终止 STOP，恰好落在官方可接受范围。本表对两方采用相同处理。对 1,256 条这类轨迹重置同一环境，复现原动作前缀至实际终止位置；将失败作为未发出策略 STOP，用评测器的原地转向动作补至 500 步，按原 Habitat 评分器读取结果。补步仅用于触发时限。其余轨迹沿用已验证的原始结果。每种方法主动到点的距离和朝向由原始位姿与实际动作独立核验。','']
        lines+=['| 方法 | HSSD 成功 | SR | SPL | MP3D 成功 | SR | SPL |','|---|---:|---:|---:|---:|---:|---:|']
        t={(r['dataset'],r['method']):r for r in values}
        for m in ('habitat_snap','ok_robot','mt_eqa','partnr','ours'):
            a,b=t['hssd',m],t['mp3d',m]
            lines+=['| {} | {} | {:.2%} | {:.4f} | {} | {:.2%} | {:.4f} |'.format(names[m],a['hits'],float(a['sr']),float(a['spl']),b['hits'],float(b['sr']),float(b['spl']))]
    lines+=['','SPL 沿用原有效分母，HSSD 为 1,217，MP3D 为 2,195。原口径下与 PARTNR 配对，HSSD 仅本文成功 144 条、仅 PARTNR 成功 66 条；MP3D 分别为 222 和 162 条。以建筑为单位重采样 10,000 次，本文减 PARTNR 的 SR 差在 HSSD 的 95% 区间为 +2.15 至 +10.43 个百分点，在 MP3D 为 −1.00 至 +6.79 个百分点。SPL 差的区间分别为 +0.0618 至 +0.1311、+0.0204 至 +0.1215。','','本表各组得到相同的原始地图及实例信息，但独立生成候选。各论文策略迁移到类别任务、多高度 NavMesh 和离散控制时使用的转换在协议中说明。使用同一套双图候选的历史成绩应单列为选点实验。','','[逐任务原评分](episodes.csv) · [逐任务停车复核](method-stop-episodes.csv) · [逐建筑](scenes.csv) · [配对区间](paired.csv) · [实验协议](../协议.md)']
    (P/'独立对照与停车核验.md').write_text('\n'.join(lines)+'\n')
    files=('method-stop-episodes.csv','method-stop-summary.csv','独立对照与停车核验.md')
    with tarfile.open(ROOT/'stop-audit-release.tgz','w:gz',compresslevel=1) as out:
        for f in files:out.add(P/f,arcname='results/'+f)
        out.add(ROOT/'stop-audit',arcname='stop-audit')
        for f in ('abort_replay.py','terminal-pilot.json','fast-view-parity.json'):
            out.add(ROOT/f,arcname=f)
    print(hashlib.sha256((ROOT/'stop-audit-release.tgz').read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
