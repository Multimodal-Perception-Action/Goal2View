import json
import statistics
from context_run import *
from worth import worth_switching

METHODS=("short","always","cond","margin")

def metrics(rows):
    agg={}
    shared=[r for r in rows if all(r[t+"_hit"] for t in METHODS)]
    for t in METHODS:
        spl=[r[t+"_spl"] for r in rows if r[t+"_spl"] is not None]
        agg[t]=dict(hit=sum(r[t+"_hit"] for r in rows),n=len(rows),sr=sum(r[t+"_hit"] for r in rows)/len(rows),
                    spl=statistics.mean(spl) if spl else None,spl_n=len(spl),common_n=len(shared),
                    common_m=statistics.mean(r[t+"_length"] for r in shared) if shared else None)
    for t in METHODS[:-1]:
        changes=[r["margin_length"]-r[t+"_length"] for r in shared]
        agg["vs_"+t]=dict(gains=sum(r["margin_hit"]>r[t+"_hit"] for r in rows),losses=sum(r["margin_hit"]<r[t+"_hit"] for r in rows),
                           longer=sum(x>.001 for x in changes),shorter=sum(x<-.001 for x in changes))
    agg["proposed"]=sum(r["proposal"]!=r["old"] for r in rows)
    agg["switched"]=sum(r["chosen"]!=r["old"] for r in rows)
    return agg

def summarize(phase):
    old={(r["dataset"],r["key"]):r for r in csvrows(PREV/"full-episodes.csv")}
    histories={(r["dataset"],r["key"]):r for r in csvrows(ALWAYS/"full-episodes.csv")}
    co=json.loads((ALWAYS/"cohort.json").read_bytes())
    rows=[]
    for ds in ("hssd","mp3d"):
        for scene,ids in phase_jobs(ds,phase).items():
            for i in ids:
                key=scene+"/"+i
                z=stored(path(ds,key)); r=old[ds,key]; hist=histories[ds,key]
                assert z["key"]==key and z["digest"]==hist["digest"]==r["digest"]
                assert z["instance"]==int(r["instance"]) if r["instance"] else z["instance"] is None
                res=z["run"]
                validate_run(res,z["initial"])
                assert (str(z["chosen"]) if z["chosen"] is not None else "") in (r["short_idx"],r["cond_idx"])
                old_id=int(r["short_idx"]) if r["short_idx"] else None
                cond_id=int(r["cond_idx"]) if r["cond_idx"] else None
                assert z["old"]==old_id and z["proposed"]==cond_id
                accept=False
                row=dict(dataset=ds,key=key,scene=scene,digest=z["digest"],old=z["old"],proposal=z["proposed"],chosen=z["chosen"],
                         support=z["support"],proposed_support=z["proposed_support"],credit_m=z["credit_m"],cost_m=z["cost_m"],
                         step_m=z["step_m"],margin_hit=res["success"],margin_spl=res["spl"] if r["short_spl"] else None,
                         margin_length=res["length_m"],margin_final=res["final"],margin_stop=res["actions"][-1]==0)
                if cond_id!=old_id:
                    ns,os=int(hist["new_support"]),int(hist["old_support"])
                    accept,_=worth_switching(os,ns,float(hist["extra_planned_m"]),z["step_m"])
                    assert (accept and z["chosen"]==cond_id) or (not accept and z["chosen"]==old_id)
                for t in METHODS[:-1]:
                    row[t+"_hit"]=int(r[t+"_hit"])
                    row[t+"_spl"]=float(r[t+"_spl"]) if r[t+"_spl"] else None
                    row[t+"_length"]=float(r[t+"_length"])
                ref="cond" if z["chosen"]==cond_id else "short"
                assert abs(row["margin_length"]-row[ref+"_length"])<=.001 and row["margin_hit"]==row[ref+"_hit"]
                if row[ref+"_spl"] is not None: assert abs(row["margin_spl"]-row[ref+"_spl"])<.0001
                rows.append(row)
    assert len({(r["dataset"],r["key"]) for r in rows})==len(rows)
    datasets={d:[r for r in rows if r["dataset"]==d] for d in ("hssd","mp3d")}
    if phase=="full": assert [len(rr) for rr in datasets.values()]==[1248,2195]
    result={d:metrics(rr) for d,rr in datasets.items()}
    mapg=set(co["mapg_only"]); distinct=set(co["ours_only"])
    rescued={k for k in mapg if old["mp3d",k]["cond_hit"]=="1"}
    assert len(rescued)==28 and len(mapg)==52 and len(distinct)==17
    for name,keys in (("rescued28",rescued),("mapg52",mapg),("ours17",distinct)):
        part=[r for r in datasets["mp3d"] if r["key"] in keys]
        assert len(part)==len(keys)
        result[name]=dict(n=len(part),hits=sum(r["margin_hit"] for r in part),
                          lost=[r["key"] for r in part if not r["margin_hit"] and r["cond_hit"]],
                          gained=[r["key"] for r in part if r["margin_hit"] and not r["cond_hit"]])
    replay={r["key"] for r in csvrows(ROOT/"hssd-replay.csv") if r["version"]=="cond"}
    dr=[r for r in datasets["hssd"] if r["key"] in replay]
    assert len(dr)==len(replay)
    result["detours"]=metrics(dr)
    common=[r for r in dr if all(r[t+"_hit"] for t in METHODS)]
    result["detour_extra"]=dict(n=len(common),cond=statistics.mean(r["cond_length"]-r["short_length"] for r in common),
                                margin=statistics.mean(r["margin_length"]-r["short_length"] for r in common))
    if phase=="full":
        pilot=json.loads((ROOT/"pilot-summary.json").read_bytes())
        assert all(result[k]==pilot[k] for k in ("rescued28","mapg52","ours17","detours","detour_extra"))
    dump_csv(ROOT/(phase+"-episodes.csv"),rows)
    save(ROOT/(phase+"-summary.json"),result)
    print(phase, {d:(v["margin"]["hit"],v["margin"]["n"]) for d,v in result.items() if "margin" in v and isinstance(v["margin"],dict)},result["rescued28"],flush=True)

