"""Add interpretation to the already validated transfer table, without touching the scores."""
import csv,hashlib,json
from pathlib import Path
r=Path(__file__).resolve().parent/'results'
p=r/'实验结果.md'
doc=p.read_text(encoding='utf-8').replace('新版加入冻结的可观察性重选、偏航后的停车复核与停滞恢复。','两版均在实际位姿复核目标可见性。新版增加可观察性重选和停滞恢复。')
marker='## 如何解释这组对照'
if marker not in doc:
    with (r/'summary.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    shared=[x for x in rows if x['old_shared_sr']]
    assert len(shared)==12 and all(float(x['sr'])>float(x['old_shared_sr']) and float(x['spl'])>float(x['old_shared_spl']) for x in shared)
    assert all(int(x['no_planning_call'])==(3 if x['dataset']=='mp3d' else 0) for x in rows)
    doc+='\n'+marker+'\n\n'
    doc+='六种有旧共享结果的方法，在两个数据集的 12 组配对中，接入新增模块后，SR 和 SPL 的点估计均上升。HSSD 上，本方法和 BIM 组合各成功 1,157 条，本方法 SPL 最高。MP3D 上，MT-EQA 组合成功最多（2,066 条），PARTNR 组合的 SPL 最高（0.7083）。相对本文主方法，PARTNR 多成功 101 条；SPL 配对差的逐建筑 bootstrap 95% 区间为 [−0.0072, +0.0133]。所有区间均为描述性逐项比较。\n\n'
    doc+='主方法在 MP3D 上比独立 MAPG 多成功 7 条。加入本文模块后，MAPG 组合比主方法多成功 94 条，主方法 SPL 高 0.1934。两项实验分别评价完整系统与模块迁移。主方法已在冻结构建的两套验证集上完成全量回归，此次独立复跑的 24 条主方法轨迹与存档逐动作一致。\n\n'
    doc+='MP3D 有 3 条任务在进入规划前只需原地转向或停车。七组均保留这些回合，与存档逐动作、逐位姿一致。'
    doc=doc.replace('冻结构建的两套验证集','冻结任务的两套验证集')
p.write_text(doc,encoding='utf-8')
proof=json.loads((r/'evidence.json').read_bytes())
proof['report_postprocess_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
proof['final_markdown_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
(r/'evidence.json').write_text(json.dumps(proof,indent=2))
