"""Read-only paired STOP audit, never loaded by the policies."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
def distance(a,b):return sum((x-y)**2 for x,y in zip(a,b))**.5
def audit(ds):
    source=ROOT/"readout"/(ds+"-full.csv"); paired=defaultdict(dict)
    for row in csv.DictReader(source.open()):paired[row["key"]][row["method"]]=row
    summary={};detail=[]
    for l,r in (("A","B"),("C","D")):
        for a,b in ((1,0),(0,1)):
            keys=[k for k,v in paired.items() if int(v[l]["hit"])==a and int(v[r]["hit"])==b]
            stats=dict(n=len(keys),reason=Counter(),tail50=Counter(),veto=Counter(),unverified_stop=Counter())
            diverge=Counter();taildist=[];veto=[]; stay=0
            for k in keys:
                rec=json.loads(gzip.decompress((ROOT/"episodes"/ds/(k+".json.gz")).read_bytes()))["methods"]
                x,y=rec[l],rec[r]
                acts,pos=y["actions"],y["positions"]
                action_tail=acts[-50:]; trace=pos[-len(action_tail)-1:]
                travel=sum(distance(i,j) for i,j in zip(trace,trace[1:]))
                dtype=("all turns" if all(i in (2,3) for i in action_tail) else "with forward" if 1 in action_tail else "other")
                stats["tail50"][dtype]+=1; stats["reason"][y["reason"] or "timeout"]+=1
                stats["veto"]["yes" if y["vetoed"] else "no"]+=1;veto.append(y["vetoed"])
                stats["unverified_stop"][x["reason"] or "timeout"]+=1
                taildist.append(travel);stay+=travel<.001
                idx=next((i for i,(u,v) in enumerate(zip(x["actions"],acts)) if u!=v),None)
                if idx is not None:diverge[f"{x['actions'][idx]}->{acts[idx]}"]+=1
                detail.append(dict(key=k,contrast=l+r,pre_hit=a,post_hit=b,start_reason=x["reason"],end_reason=y["reason"],
                                   end_steps=len(acts),vetoed_cells=y["vetoed"],end_plans=len(y["plans"]),
                                   end_last50_motion=travel,end_last50_type=dtype,end_last50_left=action_tail.count(2),
                                   end_last50_right=action_tail.count(3),first_action_difference=idx))
            stats.update(tail50_travel_under_1mm=stay,first_action_difference=diverge,
                         tail50_median_distance=statistics.median(taildist) if keys else None,
                         median_rejected_candidate_cells=statistics.median(veto) if keys else None)
            summary[f"{l}{a}-{r}{b}"]=stats
    base=ROOT/"readout"
    (base/(ds+"-stop-attribution.json")).write_text(json.dumps(summary,indent=2)+"\n")
    with (base/(ds+"-stop-attribution.csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,detail[0].keys());w.writeheader();w.writerows(detail)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":audit(sys.argv[1])

