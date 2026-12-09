from collections import Counter
import math
import statistics
import sys
from io_data import *


def statistics_for(rows):
    s=Counter()
    for r in rows:
        s["old_hits"]+=r["old_hit"];s["new_hits"]+=r["hit"]
        s["rescued"]+=r["hit"]>r["old_hit"];s["lost"]+=r["hit"]<r["old_hit"]
        s["latched"]+=r["latch_tick"] is not None
        s["old_timeout"]+=r["old_steps"]==500 and not r["old_stop"]
        s["new_timeout"]+=r["steps"]==500 and not r["stop"]
    valid=[r for r in rows if r["old_spl"] is not None]
    return dict(n=len(rows),**s,old_sr=s["old_hits"]/len(rows),sr=s["new_hits"]/len(rows),spl_n=len(valid),
                old_spl=statistics.mean(r["old_spl"] for r in valid) if valid else None,
                spl=statistics.mean(r["spl"] for r in valid) if valid else None)


def run(phase):
    rows=[];groups={}
    old_lookup={}
    for ds in ("hssd","mp3d"):
        old_lookup[ds]=old_rows(ds)
        ref=old_lookup[ds]
        for scene,ids in experiment_ids(ds,phase).items():
            for i in ids:
                key=scene+"/"+i
                old=read_record(ds,key)
                new=stored(record_path("repair",ds,key))
                assert new["key"]==key and new["candidate_digest"]==old["pools"]["dual"]["digest"]
                for method,rr in new["methods"].items():
                    prev=old["pools"]["dual"]["methods"][method]
                    reference=ref[key,method]
                    assert int(reference["hit"])==prev["success"] and rr["goal"]==prev["endpoint"]
                    validate_run(rr,new["initial"])
                    eligible=bool(reference["spl"])
                    rows.append(dict(dataset=ds,key=key,method=method,selected=int(reference["selected"]),
                                  old_hit=prev["success"],hit=rr["success"],old_spl=prev["spl"] if eligible else None,
                                  spl=rr["spl"] if eligible else None,old_steps=len(prev["actions"]),steps=len(rr["actions"]),
                                  old_stop=prev["actions"][-1]==0,stop=rr["actions"][-1]==0,latch_tick=rr["latch_tick"],
                                  period=rr["detected_period"],old_reason=prev["reason"],reason=rr["reason"],
                                  old_length_m=prev["length_m"],length_m=rr["length_m"],old_final=prev["final"],final=rr["final"]))
    ids125=set(targets());hard=set(challenge())
    for ds in ("hssd","mp3d"):
        basepilot={s+"/"+i for s,ids in manifest(ds)["pilot"].items() for i in ids}
        for method in ("visibility","mapg"):
            sub=[r for r in rows if r["dataset"]==ds and r["method"]==method]
            assert len({r["key"] for r in sub})==len(sub)
            groups[ds+"/"+method]=statistics_for(sub)
            if phase=="full":assert len(sub)=={"hssd":1248,"mp3d":2195}[ds]
            if phase=="pilot":
                reg=[r for r in sub if r["key"] in basepilot]
                assert len(reg)==12
                groups[ds+"/"+method+"/original12"]=statistics_for(reg)
            if ds=="hssd":
                for lbl,keys in ([("challenge8",hard)] if phase=="pilot" else [("diagnosed125",ids125),("outside125",{r["key"] for r in sub}-ids125)]):
                    chunk=[r for r in sub if r["key"] in keys]
                    assert len(chunk)==len(keys)
                    groups[ds+"/"+method+"/"+lbl]=statistics_for(chunk)
    dump_csv(ROOT/(phase+"-paired.csv"),rows)
    save(ROOT/(phase+"-summary.json"),groups)
    if phase=="pilot":
        challenge_result=groups["hssd/visibility/challenge8"]
        assert challenge_result["latched"] and challenge_result["rescued"], "mechanism not validated"
    save(ROOT/(phase+"-passed.json"),dict(phase=phase,validated=True))
    print(json.dumps(groups),flush=True)


if __name__=="__main__":run(sys.argv[1])

