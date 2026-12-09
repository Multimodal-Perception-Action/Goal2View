"""Finish the comparison on the server even if the SSH client disconnects."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from campaign import ROOT,METHODS
def main():
    while not all((ROOT/'gates'/(m+'-full.json')).is_file() for m in METHODS):
        if (ROOT/'campaign.log').exists() and 'FAILED ' in (ROOT/'campaign.log').read_text():
            raise RuntimeError('A method gate failed; inspect campaign.log before sealing.')
        time.sleep(15)
    subprocess.run([sys.executable,str(ROOT/'report.py')],check=True)
    rows=list(csv.DictReader((ROOT/'results/summary.csv').open()))
    lookup={(r['dataset'],r['method']):r for r in rows}
    names=dict(partnr='PARTNR 家具技能适配',mt_eqa='MT-EQA 最佳视点专家适配',ok_robot='OK-Robot 几何站位适配',
               habitat_snap='Habitat 最近吸附点',ours='本文多高度双图')
    lines=['# 已知 Mesh 的独立类别导航全量结果','',
           '| 方法 | HSSD 成功数 / 1248 | SR | SPL | MP3D 成功数 / 2195 | SR | SPL |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for m in ('habitat_snap','ok_robot','mt_eqa','partnr','ours'):
        h,p=lookup['hssd',m],lookup['mp3d',m]
        lines.append('| {} | {} | {:.2%} | {:.4f} | {} | {:.2%} | {:.4f} |'.format(names[m],h['hits'],
             float(h['sr']),float(h['spl']),p['hits'],float(p['sr']),float(p['spl'])))
    lines+=['','每个外部方法使用自身几何候选及独立终止条件。所有方法共用已知位姿和公开离散动作。原始类别任务允许在任意同类实例处成功。HSSD 的 SPL 使用 1,217 条有效记录，MP3D 使用全部 2,195 条。本文结果从封存逐步轨迹重新核验。方法来源及对类别任务、楼层、离散执行的适配见协议。','',
            '[逐任务](episodes.csv) · [逐建筑](scenes.csv) · [配对得失与按建筑 95% 区间](paired.csv) · [原始终止计数](summary.csv)']
    (ROOT/'results/结果.md').write_text('\n'.join(lines)+'\n')
    for filename,paths in [('readout.tgz',[ROOT/'results',ROOT/'gates',ROOT/'协议.md',ROOT/'author-oracle-nav.yaml']),
                           ('trajectories.tgz',[ROOT/'episodes',ROOT/'proposals'])]:
        dst=ROOT/filename
        tmp=dst.with_suffix('.partial')
        with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:
            for path in paths:tar.add(path,arcname=path.name)
        tmp.replace(dst)
    with (ROOT/'SHA256SUMS').open('w') as f:
        for name in ('readout.tgz','trajectories.tgz'):
            h=hashlib.sha256()
            with (ROOT/name).open('rb') as stream:
                for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
            f.write(h.hexdigest()+'  '+name+'\n')
    print('SEALED',flush=True)
if __name__=='__main__':main()
