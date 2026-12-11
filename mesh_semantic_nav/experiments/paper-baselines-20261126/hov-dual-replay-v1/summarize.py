"""Summarize verified native replays, first divergences, and endpoint crossovers."""
import csv
import json
import statistics
from collections import Counter, defaultdict
import numpy as np
from audit import OUT, paths, load_table, write_csv


def median(v):
    return statistics.median(v) if v else None


def summarize():
    groups=defaultdict(list)
    table=[]
    controls=[]
    category=[]
    for row in load_table():
        key=row["key"]
        if float(row["dual_SR"])==float(row["hovsg_SR"]):continue
        r=json.loads((OUT/"cases"/(key+".json")).read_bytes())
        assert r["key"]==key and r["verified"]
        obs=r["original"]
        win="dual" if obs["dual"]["success"] else "hov"
        fail="hov" if win=="dual" else "dual"
        group=win+"_only"
        first={m:o["plans"][0] if o["plans"] else {} for m,o in obs.items()}
        d,h=first["dual"],first["hov"]
        same_inputs=all(d.get(f)==h.get(f) and d.get(f) is not None for f in ("target_hash","free_hash"))
        assert same_inputs
        if not d["ok"] or not h["ok"]:
            assert d["ok"]!=h["ok"]
            fork="one_has_no_initial_plan"
        elif d["endpoint"]!=h["endpoint"]:
            fork="different_initial_endpoint"
        elif d["route_hash"]!=h["route_hash"]:
            fork="same_endpoint_different_route"
        else:
            fork="same_initial_route"
        old={m:json.loads(p.read_bytes()) for m,p in paths(key).items()}
        step=next((i for i,(a,b) in enumerate(zip(old["dual"]["actions"],old["hov"]["actions"])) if a!=b),None)
        why=obs[fail]["stop"]
        if why is None and obs[fail]["steps"]==500:why="500_step_limit"
        distance=obs[fail]["final"]
        case=dict(key=key,category=r["category"],winner=win,first_fork=fork,first_different_action_step_zero_based=step,
            failure_stop=why,failed_final_geodesic_m=distance,failed_ever_inside_10cm=obs[fail]["ever_inside"],
            failed_min_geodesic_m=obs[fail]["min_geodesic"],same_initial_input_masks=same_inputs)
        for m in ("dual","hov"):
            f=first[m];o=obs[m]
            case.update({m+"_endpoint_rc":str(f.get("endpoint","")),m+"_instance_node":f.get("owner"),
                m+"_planned_endpoint_to_viewpoint_m":f.get("end_geodesic"),m+"_first_plan_length_m":f.get("plan_length"),
                m+"_plan_calls":len(o["plans"]),m+"_length_m":o["length"],m+"_final_to_viewpoint_m":o["final"],
                m+"_stop":o["stop"],m+"_actions_eq_archive":o["actions_equal"],m+"_max_pose_error_m":o["max_pose_error"]})
        ctrl=r["controlled"]
        ctype="not_applicable"
        if ctrl:
            assert fork=="different_initial_endpoint" and len(ctrl)==4
            oown=ctrl[fail+"_to_"+fail]
            wown=ctrl[win+"_to_"+win]
            swap=ctrl[fail+"_to_"+win]
            reverse=ctrl[win+"_to_"+fail]
            winctrl=(wown["success"]==1);lossctrl=(oown["success"]==0)
            if not (winctrl and lossctrl): ctype="self_control_changed_outcome"
            elif swap["success"] and not reverse["success"]: ctype="both_follow_endpoint"
            elif swap["success"]: ctype="loss_rescued_winner_still_wins"
            elif not reverse["success"]: ctype="winner_lost_loser_still_fails"
            else: ctype="neither_changes_outcome"
            for k,u in ctrl.items():
                controls.append(dict(key=key,winner=win,run=k,success=u["success"],steps=u["steps"],stop=u["stop"],
                    length_m=u["length"],final_m=u["final"],matches_original_actions=u["matches_archived_actions"],
                    first_plan_ok=u["plans"][0]["ok"] if u["plans"] else None))
            case["own_fixed_same_actions_both"]=wown["matches_archived_actions"] and oown["matches_archived_actions"]
            case["failed_method_fix_own_success"]=oown["success"]
            case["winning_method_fix_own_success"]=wown["success"]
            case["failed_method_swap_to_winner_success"]=swap["success"]
            case["winning_method_swap_to_failed_success"]=reverse["success"]
        else:
            for k in ["own_fixed_same_actions_both","failed_method_fix_own_success","winning_method_fix_own_success",
                      "failed_method_swap_to_winner_success","winning_method_swap_to_failed_success"]:case[k]=None
        case["crossover"]=ctype
        table.append(case);groups[group].append(case)
    assert len(table)==71
    write_csv("discordant_71.csv",table)
    if controls:write_csv("endpoint_interventions.csv",controls)
    counts={}
    for g,x in groups.items():
        counts[g]={"n":len(x),"first_fork":dict(Counter(r["first_fork"] for r in x)),
            "stops":dict(Counter(r["failure_stop"] for r in x)), "controls":dict(Counter(r["crossover"] for r in x)),
            "both_self_actions_match":sum(r["own_fixed_same_actions_both"] is True for r in x),
            "ever_in_10cm":sum(r["failed_ever_inside_10cm"] for r in x),
            "median_failed_distance_semantic_stop":median([r["failed_final_geodesic_m"] for r in x if r["failure_stop"]=="at_standable_semantic_region"]),
            "different_end_same_instance":sum(r["first_fork"]=="different_initial_endpoint" and r["hov_instance_node"]==r["dual_instance_node"] for r in x),
            "different_end_different_instance":sum(r["first_fork"]=="different_initial_endpoint" and r["hov_instance_node"]!=r["dual_instance_node"] for r in x)}
    counts["max_pose_error_m"]=max(max(r["dual_max_pose_error_m"],r["hov_max_pose_error_m"]) for r in table)
    with (OUT/"all_1248.csv").open(encoding="utf-8-sig") as f: allrows=list(csv.DictReader(f))
    bins=defaultdict(list)
    for r in allrows: bins[r["key"].split("/")[0]].append(r)
    scenes=[]
    for scene,rs in bins.items():
        finite=[r for r in rs if r["dual_spl"]!="" and r["hov_spl"]!=""]
        n=len(rs);du=sum(r["group"]=="dual_only" for r in rs);ho=sum(r["group"]=="hov_only" for r in rs)
        spl=sum(float(r["dual_spl"])-float(r["hov_spl"]) for r in finite)
        scenes.append(dict(scene=scene,n=n,dual_only=du,hov_only=ho,both=sum(r["group"]=="both" for r in rs),
            delta_sr_dual_minus_hov=(du-ho)/n,n_spl=len(finite),sum_delta_spl=spl,delta_mean_spl=spl/len(finite) if finite else None))
    write_csv("paired_scenes_42.csv",scenes)
    # Resample whole scenes; macro-region composition is respected within each draw.
    rng=np.random.default_rng(20261126)
    idx=rng.integers(0,len(scenes),(20000,len(scenes)))
    def sums(col):return np.array([s[col] for s in scenes])[idx].sum(1)
    counts["scene_bootstrap_95pct_dual_minus_hov"]={"draws":len(idx),"sr":np.quantile((sums("dual_only")-sums("hov_only"))/sums("n"),[.025,.975]).tolist(),
        "spl":np.quantile(sums("sum_delta_spl")/sums("n_spl"),[.025,.975]).tolist()}
    counts["cross_runs"]=len(controls)
    for case in table:
        for test in ("both_follow_endpoint","neither_changes_outcome","same_endpoint_different_route","one_has_no_initial_plan"):
            if test not in [x["tag"] for x in category] and test in (case["first_fork"],case["crossover"]):
                category.append(dict(tag=test,key=case["key"]))
    counts["example_keys"]=category
    (OUT/"replay_summary.json").write_text(json.dumps(counts,indent=2))
    print(json.dumps(counts,indent=2))

if __name__=="__main__": summarize()
