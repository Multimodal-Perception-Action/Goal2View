"""Publish paired, original-score and method-issued STOP readouts from the two archives."""
import csv
import json
from pathlib import Path
from report import BASE, DATA, METHODS, ROOT, write_csv

NAMES = {'habitat_snap':'Habitat Snap 几何基线','ok_robot':'OK-Robot 站位适配',
         'mt_eqa':'MT-EQA 视点适配','partnr':'PARTNR 站位适配','mapg':'MAPG 类别选点适配',
         'bim':'BIM 巡检视点重实现','hovsg':'HOV-SG 骨架导航适配','ours':'双图完整版'}


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def main():
    dest=ROOT/'results'
    records = {}
    independent = read(BASE/'method-stop-summary.csv')
    strict = {(r['dataset'],r['method']):r for r in independent}
    for r in read(BASE/'summary.csv'):
        k=(r['dataset'],r['method'])
        records[k]=dict(dataset=k[0],method=k[1],origin='archived',n=int(r['n']),spl_n=int(r['spl_n']),
            hits=int(r['hits']),sr=float(r['sr']),spl=float(r['spl']),strict_hits=int(strict[k]['hits']),
            strict_sr=float(strict[k]['sr']),strict_spl=float(strict[k]['spl']))
    for r in read(dest/'summary.csv'):
        m=r['method'];d=r['dataset']
        if m=='ours_archived':
            assert int(r['hits'])==records[d,'ours']['hits']
            continue
        assert m in METHODS
        records[d,m]=dict(dataset=d,method=m,origin='this_run',n=int(r['n']),spl_n=int(r['valid_spl']),
            hits=int(r['hits']),sr=float(r['sr']),spl=float(r['spl']),strict_hits=int(r['hits']),
            strict_sr=float(r['sr']),strict_spl=float(r['spl']))
    items = list(records.values())
    write_csv(dest/'all-independent.csv',items)
    pairs=read(dest/'paired.csv')
    text=['# 已知标注 Mesh 的独立导航对照','',
        '两个数据集均按原冻结任务逐条配对。本次每种方法在 HSSD 和 MP3D 各通过 12 条先导；全集分别包含 1,248 条、2,195 条，先导已包含在全集。新增三种方法共执行 10,329 个方法–任务组合。两套数据集的 SPL 有效分母分别为 1,217 和 2,195。','',
        '| 方法 | HSSD 命中 | HSSD SR | HSSD SPL | MP3D 命中 | MP3D SR | MP3D SPL |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m in sorted([m for m in NAMES if m!='ours'],key=lambda x:records['hssd',x]['sr'])+['ours']:
        h,p=records['hssd',m],records['mp3d',m]
        text.append(f"| {NAMES[m]} | {h['hits']} | {h['sr']:.2%} | {h['spl']:.4f} | {p['hits']} | {p['sr']:.2%} | {p['spl']:.4f} |")
    text.extend(['','MAPG、BIM、HOV-SG 来自本轮独立执行。其他行沿用同任务的封存结果。原评分保留归档时发出的全部 STOP。进一步要求方法主动到站时，双图在 HSSD 为 1,092/1,248、SPL 0.6612，在 MP3D 为 1,896/2,195、SPL 0.6827。三种新适配均只在自身到站条件成立时发出 STOP，因此这一口径下成绩相同。所有方法的两套口径均见 all-independent.csv。','',
        '## 同任务配对','',
        '下表差值按外部方法减双图计算。置信区间按建筑有放回抽样 10,000 次，HSSD 有 42 栋，MP3D 有 11 栋。路径比较仅限双方均成功的任务。','',
        '| 数据集 | 方法 | 外部独胜 | 双图独胜 | 双方成功 | SR 差与 95% 区间（百分点） | SPL 差与 95% 区间 | 共同成功实际路程（外部 / 双图，米） |',
        '|---|---|---:|---:|---:|---|---|---:|'])
    for r in pairs:
        lo,hi=json.loads(r['ci_sr_pp']);a,b=json.loads(r['ci_spl'])
        text.append(f"| {r['dataset'].upper()} | {NAMES[r['method']]} | {r['only_method']} | {r['only_ours']} | {r['both']} | {float(r['change_sr_pp']):+.2f} [{lo:+.2f}, {hi:+.2f}] | {float(r['change_spl']):+.4f} [{a:+.4f}, {b:+.4f}] | {float(r['joint_method_length_m']):.2f} / {float(r['joint_ours_length_m']):.2f} |")
    text.extend(['','## 适配与可复查材料','',
        '三种适配均获得完整标注 Mesh、全部同类实例、多高度 NavMesh 和相同 Habitat 动作接口，并各自生成站位、选择实例和判定停车。MAPG 使用作者的概率打分函数，方向离散和类别任务的到点 STOP 由本实验实现。BIM 按论文重实现粒子群和巡检质量复核，相机采用固定俯仰。HOV-SG 复用作者函数生成的通行骨架，将实例中心关联到最近可达骨架节点，选实例和到站判定在本实验中实现。巡检视点和骨架终点各有自己的优化目标，因此成绩衡量这些规则迁移到 ObjectNav 的效果。','',
        '本次轨迹位于上一级 episodes/，episodes.csv 给出每条轨迹的相对路径和 SHA-256。协议.md 记录算法来源、搜索与停车规则、适配范围和超时记法。results/summary.csv 记录三组逐数据集的主动 STOP、实际移动和失败原因计数。'])
    (dest/'结果.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


if __name__=='__main__':main()
