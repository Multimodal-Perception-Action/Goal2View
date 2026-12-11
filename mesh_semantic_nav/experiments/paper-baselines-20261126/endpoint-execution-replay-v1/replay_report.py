from collections import Counter
from statistics import median
from io_data import *


def run():
    details=[];compact=[];groups=Counter();periods=Counter()
    for key in targets():
        obj=stored(record_path("diagnosis","hssd",key))
        tracks=obj["tracks"]
        for m,r in tracks.items():
            info={k:v for k,v in r.items() if k not in ("actions","positions","ref_distances_m","goal_distances_m")}
            details.append(dict(key=key,instance=obj["instance"],method=m,**info))
        r=tracks["visibility"];p=tracks["mapg"]
        hit_on_path=r["first_eligible_stop_tick"] is not None
        if r["last_action"]!=0:
            reason="limit_after_eligible" if hit_on_path else "limit_without_eligible"
        elif hit_on_path:
            reason="stop_outside_after_passing"
        else:
            reason="stop_outside_never_entered"
        groups[reason]+=1
        periods[str(r["final_period"])]+=1
        compact.append(dict(key=key,instance=obj["instance"],class_of_failure=reason,
                 goal_official_distance_m=r["goal_ref_m"],margin_m=r["goal_margin_m"],
                 first_possible_stop_step=r["first_eligible_stop_tick"],residual_to_goal_m=r["final_goal_m"],
                 actual_official_distance_m=r["final_ref_m"],reason=r["reason"],repeat_period=r["final_period"],
                 mapg_hit=p["success"],mapg_official_distance_m=p["final_ref_m"],mapg_steps=p["steps"],
                 same_endpoint=r["goal"]==p["goal"]))
    dump_csv(ROOT/"diagnosis-paired-trajectories.csv",details)
    dump_csv(ROOT/"diagnosis-125.csv",compact)
    ours=[r for r in details if r["method"]=="visibility"]
    counts={}
    for subset, xs in [("all",ours),("timeout",[r for r in ours if r["last_action"]!=0]),("stopped",[r for r in ours if r["last_action"]==0])]:
        eligible=[r["first_eligible_stop_tick"] for r in xs if r["first_eligible_stop_tick"] is not None]
        counts[subset]=dict(n=len(xs), official_margin_le_2cm=sum(r["goal_margin_m"]<=.02 for r in xs),
             margin_median_m=median(r["goal_margin_m"] for r in xs),eligible_prior_stop=len(eligible),
             median_first_eligible_tick=median(eligible) if eligible else None,
             finals_eligible=sum(r["final_eligible"] for r in xs),
             periodic_last_three_laps=sum(r["final_period"] is not None for r in xs),
             min_goal_residual_median=median(r["min_goal_m"] for r in xs))
    output=dict(n=len(ours),classes=dict(groups),periods=dict(periods),visibility=counts,
                mapg_success=sum(r["mapg_hit"] for r in compact),
                same_goal=sum(r["same_endpoint"] for r in compact),
                max_replay_error_m=max(r["max_replay_error_m"] for r in details))
    save(ROOT/"diagnosis-summary.json",output)
    print(json.dumps(output))


if __name__=="__main__":run()

