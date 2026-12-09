import csv
import json
import statistics as st
from collections import defaultdict
from paths_run import *

def avg(rows,field):
    vals=[r[field] for r in rows if r[field] is not None]
    return st.mean(vals) if vals else None

def summarize(rows):
    out={"n":len(rows)}
    for m in ("old","mapg","new"):
        out[m]=dict(hits=sum(r[m+"_hit"] for r in rows),sr=avg(rows,m+"_hit"),spl=avg(rows,m+"_spl"),
                    spl_n=sum(r[m+"_spl"] is not None for r in rows),all_mean_length=avg(rows,m+"_length"),
                    success_mean_length=avg([r for r in rows if r[m+"_hit"]],m+"_length"),
                    selected=sum(r[m+"_selected"] for r in rows))
    for m in ("old","mapg"):
        keep=[r for r in rows if r[m+"_hit"] and r["new_hit"]]
        out[m+"_pair"]=dict(gain=sum(r["new_hit"]>r[m+"_hit"] for r in rows),
                          loss=sum(r["new_hit"]<r[m+"_hit"] for r in rows),
                          common=len(keep),old_common_m=avg(keep,m+"_length"),new_common_m=avg(keep,"new_length"))
    common=[r for r in rows if all(r[m+"_hit"] for m in ("old","mapg","new"))]
    out["common_three"]={"n":len(common),**{m:avg(common,m+"_length") for m in ("old","mapg","new")}}
    out["changed"]=sum(r["changed"] for r in rows)
    return out

def run(phase):
    with (REPAIR/"full-paired.csv").open() as f:
        orig={(r["dataset"],r["key"],r["method"]):r for r in csv.DictReader(f)}
    groups=cohort();rows=[];summary={};scene_rows=[]
    for ds in ("hssd","mp3d"):
        data=[]
        for scene,ids in jobs(ds,phase).items():
            for i in ids:
                key=scene+"/"+i
                rec=stored(record(ds,key))
                assert key==rec["key"]
                run=rec["run"];validate_run(run,rec["initial"])
                row=dict(dataset=ds,scene=scene,key=key,category=rec["category"],instance=rec["instance"],
                         digest=rec["digest"],changed=rec["picked"]!=rec["original"],
                         new_idx=rec["picked"],old_idx=rec["original"],mapg_idx=rec["mapg_pick"],
                         candidates=rec["candidate_count"],selected_from=rec["detail"]["shortlisted"],
                         old_support=rec["detail"]["old_support"],new_support=rec["detail"]["new_support"],
                         extra_planned_m=rec["detail"]["extra_m"],new_selected=int(rec["selected"]),new_hit=run["success"],
                         new_spl=run["spl"] if rec["initial"] is not None and rec["initial"]>0 else None,
                         new_length=run["length_m"],new_reason=run["reason"])
                for m,src in (("old","visibility"),("mapg","mapg")):
                    t=orig[ds,key,src]
                    row.update({m+"_selected":int(t["selected"]),m+"_hit":int(t["hit"]),
                              m+"_length":float(t["length_m"]),m+"_spl":float(t["spl"]) if t["spl"] else None})
                assert (row["new_spl"] is None)==(row["old_spl"] is None)
                rows.append(row);data.append(row)
        summary[ds]=summarize(data)
        for scene in sorted(set(r["scene"] for r in data)):
            stx=summarize([r for r in data if r["scene"]==scene])
            scene_rows.append(dict(dataset=ds,scene=scene,n=stx["n"],old_hits=stx["old"]["hits"],
                              new_hits=stx["new"]["hits"],mapg_hits=stx["mapg"]["hits"],**stx["old_pair"]))
        if ds=="mp3d":
            for k,keys in groups.items():
                sub=[r for r in data if r["key"] in set(keys)]
                assert len(sub)==len(keys)
                summary[k]=summarize(sub)
        if phase=="full":
            assert len(data)=={"hssd":1248,"mp3d":2195}[ds]
        else:
            assert len(data)=={"hssd":12,"mp3d":69}[ds]
    dump_csv(ROOT/(phase+"-episodes.csv"),rows)
    dump_csv(ROOT/(phase+"-scenes.csv"),scene_rows)
    save(ROOT/(phase+"-summary.json"),summary)
    save(ROOT/(phase+"-passed.json"),dict(phase=phase,count=len(rows)))
    print(phase,[(k,r["new"]["hits"],r["n"]) for k,r in summary.items()],flush=True)

if __name__=="__main__":run(sys.argv[1])

