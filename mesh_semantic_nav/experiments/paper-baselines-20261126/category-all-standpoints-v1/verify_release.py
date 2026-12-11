"""Cross-check per-episode truth, two reducers and pilot equivalence before delivery."""
import csv
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'

def table(path):
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))

while not ((OUT/'full-结果.md').exists() and (ROOT/'iou-checks/actions.json').exists()):
    for name in ('report.log','validate-traces.log'):
        if 'Traceback' in (ROOT/name).read_text(errors='replace'):
            raise RuntimeError(name)
    time.sleep(10)
for phase in ('pilot','full'):
    summary=OUT/(phase+'-summary.csv')
    with summary.open(encoding='utf-8',newline='') as f:data=f.read()
    if 'already_stopped' in data.splitlines()[0]:
        with summary.open('w',encoding='utf-8',newline='') as f:
            f.write(data.replace('already_stopped','no_recorded_plan',1))
main={(v['dataset'],v['method']):v for v in table(OUT/'full-summary.csv')}
assert len(main)==12
for v in table(OUT/'fast-audited.csv'):
    a=main[v['ds'],v['method']]
    assert a['hit']==v['success'] and a['n']==v['n'] and abs(float(a['spl'])-float(v['spl']))<1e-12
assert int(main['hssd','ours']['hit'])==1093 and int(main['mp3d','ours']['hit'])==1901
rows=table(OUT/'full-episodes.csv')
assert len(rows)==6*(1248+2195)
assert len({(r['dataset'],r['episode'],r['method']) for r in rows})==len(rows)
by={}
for v in rows:
    by.setdefault((v['dataset'],v['episode']),set()).add((v['candidate_sha256'],v['instances'],v['candidates']))
assert len(by)==3443 and all(len(x)==1 for x in by.values())
pilot=json.loads((ROOT/'iou-checks/actions.json').read_bytes())
assert pilot==dict(pilot=24,all_fields_equal=True)
n=sum(json.loads(f.read_bytes())['points'] for f in (ROOT/'iou-checks').glob('*-*.json'))
pairs=table(OUT/'full-paired.csv')
report=OUT/'full-结果.md'
with report.open('a',encoding='utf8') as f:
    f.write('\n\n## 配对证据\n\n')
    f.write('| 数据集 | 对照 | 仅本文成功 | 仅对照成功 | 双方均成功 | 共同成功路程（本文 / 对照，米） | 本文减对照 SR（百分点）及 95% 区间 | SPL 差及 95% 区间 |\n|---|---|---:|---:|---:|---:|---|---|\n')
    names={'mapg':'MAPG','mt_eqa_224':'MT-EQA','ok_robot':'OK-Robot','bim':'BIM','partnr_shared':'PARTNR'}
    for p in pairs:
        val=lambda k:float(p[k])
        a,b=val('common_ours_m'),val('common_other_m')
        sr=[100*val(k) for k in ('sr_delta','sr_low','sr_high')]
        spl=[val(k) for k in ('spl_delta','spl_low','spl_high')]
        f.write(f"| {p['dataset'].upper()} | {names[p['other']]} | {p['ours_only']} | {p['other_only']} | {p['common']} | {a:.2f} / {b:.2f} | {sr[0]:+.2f} [{sr[1]:+.2f}, {sr[2]:+.2f}] | {spl[0]:+.4f} [{spl[1]:+.4f}, {spl[2]:+.4f}] |\n")
    f.write(f'\n六种方法的起点、候选和评分已按全部 3,443 条任务逐一配对。MT-EQA 在 {n:,} 个站位上做过与逐点评分的最优候选集合对照，原 24 条小样本另做了独立逐动作核验。\n')
validation=dict(episodes=len(by),records=len(rows),datasets=['hssd','mp3d'],candidate_digests_equal=True,
                exhaustive_test_points=n,pilot=pilot)
(OUT/'validation.json').write_text(json.dumps(validation,indent=2))
with (OUT/'checksums.txt').open('w') as stream:
    for path in sorted(OUT.glob('full-*'))+[OUT/'validation.json']:
        stream.write(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name+'\n')
print('verified full release',flush=True)
