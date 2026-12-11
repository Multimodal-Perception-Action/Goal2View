import csv
from statistics import mean
from paths_case import *
from gate import should_rerank

def avg(rows,key):
    v=[r[key] for r in rows if r[key] is not None]
    return mean(v) if v else None

def stats(rows):
    methods=("short","always","cond")
    s=dict(n=len(rows),triggers=sum(r["trigger"] for r in rows),empty=sum(r["support"] is None for r in rows),
           changed=sum(r["cond_idx"]!=r["short_idx"] for r in rows),
           always_changed=sum(r["always_idx"]!=r["short_idx"] for r in rows))
    together=[r for r in rows if all(r[m+"_hit"] for m in methods)]
    s["common"]={"n":len(together),**{m:avg(together,m+"_length") for m in methods}}
    for m in methods:
        s[m]=dict(hits=sum(r[m+"_hit"] for r in rows),sr=avg(rows,m+"_hit"),spl=avg(rows,m+"_spl"),
                  spl_n=sum(r[m+"_spl"] is not None for r in rows),mean_length=avg(rows,m+"_length"))
    for m in ("short","always"):
        same=[r for r in rows if r["cond_hit"] and r[m+"_hit"]]
        s[m+"_pair"]=dict(gain=sum(r["cond_hit"]>r[m+"_hit"] for r in rows),loss=sum(r["cond_hit"]<r[m+"_hit"] for r in rows),
                           both=len(same),ref_common=avg(same,m+"_length"),cond_common=avg(same,"cond_length"))
    return s

def index(v):
    return int(v) if v!="" else None

def run(phase):
    with (ALWAYS/"full-episodes.csv").open() as f:
        reference={(r["dataset"],r["key"]):r for r in csv.DictReader(f)}
    co=cohort()
    rescue28={k for k in co["mapg_only"] if reference["mp3d",k]["new_hit"]=="1"}
    keep16={k for k in co["ours_only"] if reference["mp3d",k]["new_hit"]=="1"}
    assert len(rescue28)==28 and len(keep16)==16
    rows=[];summary={};scenes=[]
    for ds in ("hssd","mp3d"):
        data=[]
        for scene,ids in jobs(ds,phase).items():
            for i in ids:
                key=scene+"/"+i
                obj=stored(record(ds,key))
                r=reference[ds,key]
                assert obj["key"]==key and obj["digest"]==r["digest"]
                assert obj["old_idx"]==index(r["old_idx"]) and obj["always_idx"]==index(r["new_idx"])
                assert obj["support"]==index(r["old_support"]) and obj["trigger"]==should_rerank(obj["support"])
                a=obj["run"];validate_run(a,obj["initial"])
                row=dict(dataset=ds,key=key,scene=scene,instance=obj["instance"],digest=obj["digest"],support=obj["support"],
                         trigger=obj["trigger"],short_idx=obj["old_idx"],always_idx=obj["always_idx"],cond_idx=obj["chosen"],
                         cond_hit=a["success"],cond_spl=a["spl"] if r["old_spl"] else None,
                         cond_length=a["length_m"],cond_selected=int(obj["selected"]),cond_steps=len(a["actions"]))
                for m,tag in (("short","old"),("always","new")):
                    row.update({m+"_hit":int(r[tag+"_hit"]),m+"_spl":float(r[tag+"_spl"]) if r[tag+"_spl"] else None,
                                m+"_length":float(r[tag+"_length"]),m+"_selected":int(r[tag+"_selected"])})
                source="always" if row["trigger"] else "short"
                assert row["cond_idx"]==row[source+"_idx"] and row["cond_hit"]==row[source+"_hit"]
                assert abs(row["cond_length"]-row[source+"_length"])<.001
                assert row["cond_selected"]==row[source+"_selected"]
                data.append(row)
        assert len(data)==len({r["key"] for r in data})==({"hssd":1248,"mp3d":2195} if phase=="full" else {"hssd":12,"mp3d":69})[ds]
        rows.extend(data)
        summary[ds]=stats(data)
        for scene in sorted({r["scene"] for r in data}):
            s=stats([r for r in data if r["scene"]==scene])
            scenes.append(dict(dataset=ds,scene=scene,n=s["n"],triggers=s["triggers"],
                               short_hits=s["short"]["hits"],always_hits=s["always"]["hits"],cond_hits=s["cond"]["hits"],
                               common_n=s["common"]["n"],short_common_m=s["common"]["short"],
                               always_common_m=s["common"]["always"],cond_common_m=s["common"]["cond"]))
        if ds=="mp3d":
            for label,keys in {**co,"rescued28":rescue28,"retained16":keep16}.items():
                sub=[r for r in data if r["key"] in keys];assert len(sub)==len(keys)
                summary[label]=stats(sub)
    if phase=="full":
        import json
        pilot=json.loads((ROOT/"pilot-summary.json").read_bytes())
        for name in ("mapg_only","ours_only","rescued28","retained16","diagnose"):assert pilot[name]==summary[name]
    dump_csv(ROOT/(phase+"-episodes.csv"),rows)
    dump_csv(ROOT/(phase+"-scenes.csv"),scenes)
    save(ROOT/(phase+"-summary.json"),summary)
    save(ROOT/(phase+"-passed.json"),{"validated":True,"n":len(rows)})
    print(phase,{k:(v["cond"]["hits"],v["n"]) for k,v in summary.items()},flush=True)

