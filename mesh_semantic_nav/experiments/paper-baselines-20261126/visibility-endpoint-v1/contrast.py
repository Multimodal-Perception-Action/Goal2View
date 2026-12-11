"""Compare the two strongest candidates on matched episodes; use whole scenes for uncertainty."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
dest=Path(__file__).resolve().parent/"results"
def paired(tag):
    with (dest/(tag+"-episodes.csv")).open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    groups=defaultdict(list)
    for r in rows:groups[r["scene"]].append(r)
    def stats(data):
        won=sum(r["both_success"]=="1" and r["select_success"]=="0" for r in data)
        lost=sum(r["both_success"]=="0" and r["select_success"]=="1" for r in data)
        valid=[r for r in data if r["both_spl"]!="" and r["select_spl"]!=""]
        return [len(data),won,lost,len(valid),sum(float(r["both_spl"])-float(r["select_spl"]) for r in valid)]
    n,won,lost,n_spl,d=stats(rows)
    out=dict(n=n,both_only=won,select_only=lost,sr_both_minus_select=(won-lost)/n,spl_both_minus_select=d/n_spl)
    common=[r for r in rows if r["both_success"]=="1" and r["select_success"]=="1"]
    out["both_success_n"]=len(common)
    out["both_minus_select_common_length_m"]=float(np.mean([float(r["both_length_m"])-float(r["select_length_m"]) for r in common])) if common else None
    if len(groups)>2:
        a=np.array([stats(vals) for vals in groups.values()])
        idx=np.random.default_rng(20261126).integers(0,len(a),(20000,len(a)))
        sums=a[idx].sum(1)
        out.update(sr_ci=np.quantile((sums[:,1]-sums[:,2])/sums[:,0],[.025,.975]).tolist(),
                   spl_ci=np.quantile(sums[:,4]/sums[:,3],[.025,.975]).tolist())
    return out

if __name__=="__main__":
    x={t:paired(t) for t in ("pilot","val","other1177","blind")}
    (dest/"both-vs-select.json").write_text(json.dumps(x,indent=2))
    print(json.dumps(x))
