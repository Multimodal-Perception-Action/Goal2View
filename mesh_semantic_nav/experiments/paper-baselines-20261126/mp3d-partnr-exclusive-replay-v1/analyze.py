"""Aggregate original trajectories, the crossed interventions and independent official geometry."""
import csv
import gzip
import hashlib
import json
import math
import statistics as st
import sys
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
O='ours';P='partnr_shared'
def median(values):
    v=[x for x in values if x is not None]
    return st.median(v) if v else None
def write(name,rows):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def run():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    output=[];arms=[];cohorts={};examples=[]
    for scene,ids in manifest['jobs'].items():
        for i in ids:
            key=scene+'/'+i
            with gzip.open(ROOT/'episodes'/(key+'.json.gz')) as f:r=json.load(f)
            assert r['key']==key
            s=r['summary'];loser=r['loser'];win=P if loser==O else O
            w,l=s[win],s[loser]
            assert w['success']==1 and l['success']==0
            o,p=s[O],s[P]
            assert o['first'] and p['first']
            same=o['first']['oid']==p['first']['oid']
            endpoint=o['first']['xyz']==p['first']['xyz']
            ref='obj_o' if loser==O else 'obj_p'
            alt='obj_p' if loser==O else 'obj_o'
            tr=r['traces'][loser]
            tail=tr['positions'][-51:]
            tail_length=sum(math.dist(x,y) for x,y in zip(tail,tail[1:]))
            deferral=s.get('defer_enroute_stop')
            row=dict(key=key,scene=scene,category=r['category'],winner=win,same_first_object=same,
                same_first_stance=endpoint,first_action_diff=r['first_action_difference'],
                ours_oid=o['first']['oid'],partnr_oid=p['first']['oid'],ours_first_xyz=o['first']['xyz'],partnr_first_xyz=p['first']['xyz'],
                ours_first_official_m=o['first']['official_m'],partnr_first_official_m=p['first']['official_m'],
                ours_first_box_xz_m=o['first']['box_xz_m'],partnr_first_box_xz_m=p['first']['box_xz_m'],
                ours_first_center_xz_m=o['first']['center_xz_m'],partnr_first_center_xz_m=p['first']['center_xz_m'],
                ours_first_visibility=o['first']['visible_fraction'],partnr_first_visibility=p['first']['visible_fraction'],
                ours_first_path_m=o['first']['planned_m'],partnr_first_path_m=p['first']['planned_m'],
                ours_final_m=o['final_m'],partnr_final_m=p['final_m'],loser_reason=l['reason'],loser_first_good=l['first_good'],
                loser_last_good=l['last_good'],winner_first_good=w['first_good'],winner_last_good=w['last_good'],
                loser_ever_good=l['ever_in_range'],loser_stop_owner=l['stop_owner'],loser_last_oid=l['last']['oid'],
                loser_last_goal_gap_m=l['last_goal_gap_m'],loser_min_official_m=l['min_route_m'],
                loser_stalls=l['stalls'],loser_rejections=l['rejections'],loser_plans=l['plans'],
                loser_last50_m=tail_length,loser_last50_turns=sum(x in (2,3) for x in tr['actions'][-50:]),
                loser_last50_forwards=tr['actions'][-50:].count(1),
                swap_first_recovers=s['swap_first_'+loser]['success'],swap_first_preserves_winner=s['swap_first_'+win]['success'],
                lock_base=s[ref+'_'+loser]['success'],change_stance=s[ref+'_'+win]['success'],
                change_object=s[alt+'_'+loser]['success'],change_both=s[alt+'_'+win]['success'],
                defer_fired=None if not deferral else deferral['deferred']>0,defer_recovers=None if not deferral else deferral['success'])
            output.append(row)
            for arm,t in s.items():
                arms.append(dict(key=key,winner=win,arm=arm,success=t['success'],spl=t['spl'],final_m=t['final_m'],
                        first_object=t['first']['oid'] if t['first'] else None,first_endpoint=t['first']['xyz'] if t['first'] else None,
                        first_official_m=t['first']['official_m'] if t['first'] else None,last_good=t['last_good'],
                        ever_in_range=t['ever_in_range'],path_m=t['length_m'],plans=t['plans'],reason=t['reason']))
    assert len(output)==len(set(r['key'] for r in output))==100
    write('逐任务诊断.csv',output)
    write('站位交换与停车干预.csv',arms)
    for winner in (P,O):
        rows=[r for r in output if r['winner']==winner]
        def n(key):return sum(bool(x[key]) for x in rows)
        def group(sel):
            sub=[r for r in rows if sel(r)]
            return dict(n=len(sub),lock_base=sum(r['lock_base'] for r in sub),change_stance=sum(r['change_stance'] for r in sub),
                 change_obj=sum(r['change_object'] for r in sub),both=sum(r['change_both'] for r in sub),
                 isolated_stance_gain=sum(r['change_stance'] and not r['lock_base'] for r in sub),
                 isolated_stance_loss=sum(r['lock_base'] and not r['change_stance'] for r in sub),
                 isolated_object_gain=sum(r['change_object'] and not r['lock_base'] for r in sub),
                 isolated_object_loss=sum(r['lock_base'] and not r['change_object'] for r in sub),
                 swapped=sum(r['swap_first_recovers'] for r in sub))
        stop=[r for r in rows if r['loser_reason']=='confirmed_visible_region']
        timeout=[r for r in rows if r['loser_reason']=='step_limit']
        cohorts[winner]=dict(n=len(rows),same_object=n('same_first_object'),same_stance=n('same_first_stance'),
            first_good_loser=n('loser_first_good'),last_good_loser=n('loser_last_good'),
            first_good_winner=n('winner_first_good'),last_good_winner=n('winner_last_good'),
            swapped_loser_wins=n('swap_first_recovers'),swapped_winner_still_wins=n('swap_first_preserves_winner'),
            ever_official_loser=n('loser_ever_good'),reason=dict(Counter(r['loser_reason'] for r in rows)),
            reason_x_last_good=dict(Counter(str((r['loser_reason'],r['loser_last_good'])) for r in rows)),
            reason_x_ever_good=dict(Counter(str((r['loser_reason'],r['loser_ever_good'])) for r in rows)),
            bad_first_both=sum(not r['winner_first_good'] and not r['loser_first_good'] for r in rows),
            good_first_both=sum(r['winner_first_good'] and r['loser_first_good'] for r in rows),
            same=group(lambda r:r['same_first_object']),different=group(lambda r:not r['same_first_object']),
            matrices=dict(Counter(''.join(str(r[k]) for k in ('lock_base','change_stance','change_object','change_both')) for r in rows if not r['same_first_object'])),
            visible_stop=dict(n=len(stop),outside_planned10cm=sum(r['loser_last_goal_gap_m']>.10 for r in stop),
              on_other_owner=sum(r['loser_stop_owner']!=r['loser_last_oid'] for r in stop),
              last_good=sum(r['loser_last_good'] for r in stop),ever_good=sum(r['loser_ever_good'] for r in stop),
              median_miss_m=median(r['ours_final_m'] if winner==P else r['partnr_final_m'] for r in stop),
              median_plan_to_stop_m=median(r['loser_last_goal_gap_m'] for r in stop),
              deferred_trigger=n('defer_fired'),deferred_recovers=n('defer_recovers')),
            timeout=dict(n=len(timeout),ever_good=sum(r['loser_ever_good'] for r in timeout),
              zero_tail=sum(r['loser_last50_m']<.001 for r in timeout),
              median_tail_turns=median(r['loser_last50_turns'] for r in timeout),
              median_plans=median(r['loser_plans'] for r in timeout),
              median_tail_m=median(r['loser_last50_m'] for r in timeout)),
            same_instance_first_medians={k:median(r[k] for r in rows if r['same_first_object']) for k in
             ('ours_first_box_xz_m','partnr_first_box_xz_m','ours_first_center_xz_m','partnr_first_center_xz_m',
              'ours_first_visibility','partnr_first_visibility','ours_first_path_m','partnr_first_path_m')})
    report=dict(cohorts=cohorts,mp3d_spl=manifest['groups'],episode_count=len(output),
                replay_conditions=len(arms),source_sha256=manifest['full_csv_sha256'])
    (ROOT/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':run()
