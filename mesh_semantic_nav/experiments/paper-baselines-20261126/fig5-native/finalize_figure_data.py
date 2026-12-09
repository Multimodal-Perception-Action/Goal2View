"""Merge only complete verified hybrid measurements into Figure 5 and its prose."""
import csv,io,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PAPER=ROOT.parent.parent/'dualstance-paper-review-local'
OUT=ROOT/'results';FIG=ROOT/'figure';SOURCE=FIG/'source-data'
verified=json.loads((OUT/'local-verification.json').read_text());assert verified['status']=='passed' and verified['records']==6886
new=list(csv.DictReader((OUT/'hybrid-summary.csv').open()))
assert len(new)==4
old=list(csv.DictReader((PAPER/'data/transfer-ablation-summary.csv').open()))
new_methods={r['method'] for r in new};assert new_methods=={'ovsegdt_gt_mask','threediff_mesh_stop'}
merged=[r for r in old if r['method'] not in new_methods]+new
effects=json.loads((PAPER/'data/transfer-ablation-paired-effects.json').read_text())
new_effects=json.loads((OUT/'hybrid-paired-effects.json').read_text())
for dataset,items in new_effects.items():effects[dataset].update(items)
stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(old[0]),lineterminator='\n');writer.writeheader();writer.writerows(merged)
for dest in [PAPER/'data/transfer-ablation-summary.csv',SOURCE/'full-summary.csv']:dest.write_bytes(stream.getvalue().encode())
for dest in [PAPER/'data/transfer-ablation-paired-effects.json',SOURCE/'full-paired-effects.json']:
    dest.write_bytes((json.dumps(effects,indent=1 if dest.parent==PAPER/'data' else 2)+'\n').encode())
for filename in ['hybrid-episodes.csv','hybrid-summary.csv','hybrid-paired-effects.json','hybrid-audit.json','handoff-precision-audit.json']:
    shutil.copyfile(OUT/filename,PAPER/'data'/filename)
protocol=json.loads((ROOT/'frozen-protocol.json').read_text())
public={k:protocol[k] for k in ['frozen_at_utc','methods','tasks','manifest_sha256','baseline_summary_sha256','baseline_protocol_sha256','handoff','execution','interpretation','controls']}
public.update(protocol_sha256=verified['protocol_sha256'],archive_sha256=verified['archive_sha256'],
    code_sha256=[dict(component='/'.join(Path(k).parts[-2:]),sha256=v) for k,v in protocol['code_sha256'].items()],
    pool_sha256={k.split('/paper-baselines-20261126/')[-1]:v for k,v in protocol['pool_sha256'].items()})
(PAPER/'data/hybrid-protocol.json').write_bytes((json.dumps(public,indent=2)+'\n').encode())
methods={'bim','hovsg','ok_robot','mt_eqa_224','partnr_shared','mapg'}|new_methods
drawn=[r for r in merged if r['method'] in methods];assert len(drawn)==16
sr_gains=sum(float(r['sr'])>float(r['independent_sr']) for r in drawn)
spl_gains=sum(float(r['spl'])>float(r['independent_spl']) for r in drawn)
texpath=PAPER/'paper_template.tex';tex=texpath.read_text()
old_sentence='Pairing DualStance with six stance or routing baselines raises success in all 12 dataset comparisons and improves SPL in 11.'
sr_scope='all 16' if sr_gains==16 else f'{sr_gains} of 16'
new_sentence=f'DualStance combinations with eight external policies raise success in {sr_scope} dataset comparisons and improve SPL in {spl_gains}.'
assert tex.count(old_sentence)==1;tex=tex.replace(old_sentence,new_sentence)
old_paragraph=r"Figure~\ref{fig:transfer} pairs each of the six geometry-based adaptations with a run on the same starts and target categories. Each adapted stance policy retains its own scoring or nomination rule for the initial proposal. HOV-SG supplies its navigation skeleton. All six receive the same multi-height stance pool, can reselect a better-framed view, and share stall recovery and arrival behavior. These comparisons measure the joint effect of transferring the candidate set and controller. OVSegDT and ThreeDiff do not expose the same stance-scoring interface and are evaluated as independent policies only."
new_paragraph=r"Figure~\ref{fig:transfer} compares eight independent policies with their DualStance combinations on the same starts and target categories. The six geometry-based adaptations retain their initial stance scoring or nomination rule, or HOV-SG's navigation skeleton. They receive the common multi-height stance pool, view reselection, stall recovery and arrival behavior. These comparisons evaluate the candidate set and controller together."
new_paragraph+=r"""

OVSegDT and ThreeDiff instead retain their native navigation until they propose STOP or meet DualStance's existing stall condition. Stall requires less than 0.45\,m displacement over 48 positions, all less than 1\,m from the current pose. At that pose, the frozen DualStance controller takes over for the remaining portion of the same 500-action budget. We replay the audited native actions before this branch and verify every prefix position; the handoff uses action intent and position history, without scorer distances or outcomes. The handoff adds global known-mesh planning during execution. These two arrows measure execution-time handoff, whereas the six geometric arrows measure integration of proposal or routing backends.
""".rstrip()
assert tex.count(old_paragraph)==1;tex=tex.replace(old_paragraph,new_paragraph)
old_caption='Transfer to six external stance or routing baselines. Arrows connect independent policies (open circles) to the same policies with the DualStance stance pool and controller (arrowheads). Blue denotes HSSD and orange MP3D.'
new_caption='Independent policies (open circles) and DualStance combinations (arrowheads). OVSegDT and ThreeDiff hand off at STOP or stall; the other methods retain their stance or routing backend. Blue denotes HSSD and orange MP3D.'
assert tex.count(old_caption)==1;tex=tex.replace(old_caption,new_caption)
old_claim='SR rises in all six comparisons on each dataset. SPL rises in 11 of the 12 comparisons.'
new_claim=f'SR rises in {sr_scope} comparisons, and SPL rises in {spl_gains}.'
assert tex.count(old_claim)==1;tex=tex.replace(old_claim,new_claim)
old_rank='The transferred MT-EQA expert has the highest MP3D SR (94.12\\%), while transferred PARTNR has the highest SPL (0.7085).'
new_rank='Among the six geometric combinations, MT-EQA has the highest MP3D SR (94.12\\%), while PARTNR has the highest SPL (0.7085).'
assert tex.count(old_rank)==1;tex=tex.replace(old_rank,new_rank)
by_key={(r['dataset'],r['method']):r for r in new}
numeric=[]
for method,label in [('ovsegdt_gt_mask','OVSegDT'),('threediff_mesh_stop','ThreeDiff')]:
    h,m=by_key['hssd',method],by_key['mp3d',method]
    numeric.append(f"The {label} combination reaches {float(h['sr']):.2f}\\%/{float(m['sr']):.2f}\\% SR and {float(h['spl']):.4f}/{float(m['spl']):.4f} SPL on HSSD/MP3D.")
anchor='These scores characterize the combined policies.'
assert tex.count(anchor)==1;tex=tex.replace(anchor,anchor+'\n\n'+' '.join(numeric))
limitation='In the transfer experiment, both the proposal set and execution policy change together, so their individual contributions to each external method remain open.'
replacement='For the geometric combinations, both the proposal set and execution policy change together. The learned-policy combinations switch controllers at STOP or stall. These are distinct integration settings, and the individual contributions of the shared components remain open.'
assert tex.count(limitation)==1;tex=tex.replace(limitation,replacement)
texpath.write_bytes(tex.encode())
(ROOT/'figure-update-summary.json').write_bytes((json.dumps(dict(methods=8,metric_pairs=32,sr_gains=sr_gains,spl_gains=spl_gains,new_rows=new),indent=2)+'\n').encode())
print('FIGURE_5_DATA_AND_TEXT_READY',sr_gains,'SR gains;',spl_gains,'SPL gains',flush=True)
