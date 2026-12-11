import json
import math
from itertools import combinations
from statistics import mean
from fixed_paths import *

def summarize(phase):
    rows=[]; summaries=[]; pair=[]; scene_pairs=[]
    for ds in ("hssd","mp3d"):
        vals={g:{} for g in GROUPS}
        for sc,ids in manifest(ds)[phase].items():
            for i in ids:
                key=sc+"/"+i; z=stored(record(ds,key)); assert z["key"]==key
                for g in GROUPS:
                    p=z["pools"][g.split("/")[0]]; j=z["selected"][g]; r=z["traces"][z["trace_id"][g]]
                    assert r["goal"]==(p["points"][j] if j is not None else None)
                    validate_run(r,z["initial"])
                    assert key not in vals[g]
                    v=dict(dataset=ds,scene=sc,key=key,group=g,instance=z["instance"],digest=p["digest"],
                           count=len(p["points"]),available=int(bool(p["eligible"])),chosen=j,selected=int(j in p["eligible"]),
                           hit=r["success"],spl=r["spl"] if z["initial"] and z["initial"]>0 else None,
                           length_m=r["length_m"],steps=len(r["actions"]),reason=r["reason"],source=z["provenance"][g])
                    vals[g][key]=v; rows.append(v)
        for g,items in vals.items():
            rr=list(items.values())
            n=len(rr); expect=12 if phase=="pilot" else {"hssd":1248,"mp3d":2195}[ds]
            assert n==expect
            def total(f):return sum(r[f] for r in rr)
            sv=[r["spl"] for r in rr if r["spl"] is not None]
            summaries.append(dict(dataset=ds,group=g,n=n,available=total("available"),selected=total("selected"),
                                  success=total("hit"),SR=total("hit")/n,SPL=mean(sv),SPL_n=len(sv)))
        contrasts=[(a,b) for a,b in combinations(GROUPS[:5],2)]+[
            ("geometry/mapg","dual/mapg"),("geometry/visibility","dual/visibility"),
            ("geometry/mapg","geometry/visibility"),("dual/mapg","dual/visibility")]
        for a,b in contrasts:
            def calc(keys):
                both=[(vals[a][k],vals[b][k]) for k in keys if vals[a][k]["hit"] and vals[b][k]["hit"]]
                return dict(n=len(keys),only_a=sum(vals[a][k]["hit"] and not vals[b][k]["hit"] for k in keys),
                            only_b=sum(vals[b][k]["hit"] and not vals[a][k]["hit"] for k in keys),both=len(both),
                            neither=sum(not vals[a][k]["hit"] and not vals[b][k]["hit"] for k in keys),
                            common_length_a_m=mean(x["length_m"] for x,y in both) if both else None,
                            common_length_b_m=mean(y["length_m"] for x,y in both) if both else None)
            keys=list(vals[a])
            scenes=sorted({vals[a][k]["scene"] for k in keys})
            base=calc(keys); diffs=[]; denominators=[]
            for sc in scenes:
                tab=calc([k for k in keys if vals[a][k]["scene"]==sc]); diffs.append(tab["only_b"]-tab["only_a"]);denominators.append(tab["n"])
                scene_pairs.append(dict(dataset=ds,scene=sc,A=a,B=b,**tab))
            import random
            rand=random.Random(271127); boot=[]
            for _ in range(5000):
                indices=rand.choices(range(len(scenes)),k=len(scenes))
                boot.append(sum(diffs[i] for i in indices)/sum(denominators[i] for i in indices))
            boot.sort()
            pair.append(dict(dataset=ds,A=a,B=b,**base,SR_diff=(base["only_b"]-base["only_a"])/len(keys),
                             scene_boot_low=boot[124],scene_boot_high=boot[4874]))
    for name,tab in (("episodes",rows),("summary",summaries),("pairs",pair),("scenes",scene_pairs)):
        dump_csv(ROOT/(phase+"-"+name+".csv"),tab)
    save(ROOT/(phase+"-passed.json"),dict(validated=True,task_groups=len(rows),summary=summaries))
    print(phase,[(s["dataset"],s["group"],s["success"]) for s in summaries],flush=True)
if __name__=="__main__":
    import sys
    summarize(sys.argv[1])

