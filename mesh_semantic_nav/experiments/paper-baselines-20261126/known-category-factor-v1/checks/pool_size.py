"""Read candidate counts recorded before and after caps. No remapping or simulation."""
import csv,gzip,json,statistics,sys
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
def main(ds):
    base=ROOT/"readout"; poolstats={}
    groups=defaultdict(list)
    for r in csv.DictReader((base/(ds+"-full.csv")).open()):
        if r["method"] in "BD":groups[r["method"],r["scene"],r["category"],r["digest"]].append(r["key"])
    raw=defaultdict(list); capped=defaultdict(list)
    audit=[]
    for (method,scene,category,digest),keys in groups.items():
        name="dual" if method=="D" else "habitat"
        examples=[keys[0],keys[-1]] if len(keys)>1 else keys
        counts=[]
        for k in examples:
            r=json.loads(gzip.decompress((ROOT/"episodes"/ds/(k+".json.gz")).read_bytes()))["pools"][name]
            assert r["digest"]==digest
            counts.append((r["raw_unique"],len(r["points"])))
        assert len(set(counts))==1
        x,y=counts[0];assert x>=y
        raw[method].extend([x]*len(keys));capped[method].extend([y]*len(keys))
        audit.append(dict(method=method,scene=scene,category=category,digest=digest,n=len(keys),raw_unique=x,returned=y))
    for m in "BD":
        x,y=raw[m],capped[m]
        poolstats[m]=dict(n=len(x),raw_mean=statistics.mean(x),raw_median=statistics.median(x),capped_mean=statistics.mean(y),
                          capped_median=statistics.median(y),shrunken=sum(a>b for a,b in zip(x,y)),raw_max=max(x))
    (base/(ds+"-pool-size.json")).write_text(json.dumps(poolstats,indent=2)+"\n")
    with (base/(ds+"-pool-size.csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,audit[0].keys());w.writeheader();w.writerows(audit)
    print(json.dumps(poolstats))
if __name__=="__main__":main(sys.argv[1])

