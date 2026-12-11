"""Pair every episode by its frozen ID, checking scores against the original exports."""
import csv
import gzip
import json
import sys
from pathlib import Path
from statistics import mean
import numpy as np

D=Path(__file__).resolve().parent
E=D.parent
def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read_csv(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def mean_ok(xs):
    return mean(x for x in xs if x is not None)
def score_pair(a,b):
    return sum(x["success"] and not y["success"] for x,y in zip(a,b)),sum(y["success"] and not x["success"] for x,y in zip(a,b))

def main(phase):
    pilot=(E/"frozen/smoke-ids.txt").read_text().splitlines()
    g={x["key"]:x for x in read_csv(E/"visibility-endpoint-v1/results/val-episodes.csv")}
    h={x["key"]:x for x in read_csv(E/"external-four-v1/results/hovsg-full.csv")}
    assert set(g)==set(h) and len(g)==1248
    ks=sorted(pilot if phase=="pilot" else g)
    records={}
    for key in ks:
        with gzip.open(D/"runs"/(key+".json.gz"),"rt") as fp:live=json.load(fp)
        for route in ["grid","skeleton"]:
            for mode in ["original","select","stop","both"]:
                method=route+"_"+mode
                if route=="grid" or mode=="original":
                    row=g[key] if route=="grid" else h[key]
                    prefix=mode+"_" if route=="grid" else ""
                    sr=int(float(row[prefix+"success"]))
                    spl=row[prefix+"spl"]
                    spl=float(spl) if spl and spl.lower() not in ("nan","none") else None
                    length=float(row[mode+"_length_m"] if route=="grid" else row["distance_m"])
                    if method in live:
                        assert live[method]["success"]==sr and (spl==live[method]["spl"] or abs(spl-live[method]["spl"])<1e-6)
                else:
                    row=live[method]
                    assert row["key"]==key and row["initial"]==live["skeleton_select"]["initial"]
                    sr,spl,length=row["success"],row["spl"],row["length_m"]
                records[key,method]=dict(key=key,scene=key.split("/")[0],method=method,success=sr,spl=spl,length_m=length)
    out=D/"results"/phase
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"episodes.csv",list(records.values()))
    methods=list(dict.fromkeys(m for _,m in records))
    summary=[]; pairtable=[]; by_scene=[]
    for m in methods:
        rr=[records[k,m] for k in ks]
        ok=sum(r["success"] for r in rr)
        summary.append(dict(method=m,n=len(rr),success=ok,sr=ok/len(rr),spl=mean_ok(r["spl"] for r in rr),
                            n_spl=sum(r["spl"] is not None for r in rr)))
        for s in sorted({r["scene"] for r in rr}):
            rows=[r for r in rr if r["scene"]==s]
            by_scene.append(dict(scene=s,method=m,n=len(rows),success=sum(r["success"] for r in rows),spl=mean_ok(r["spl"] for r in rows)))
    for mode in ["original","select","stop","both"]:
        lhs=[records[k,"grid_"+mode] for k in ks]
        rhs=[records[k,"skeleton_"+mode] for k in ks]
        gain,loss=score_pair(lhs,rhs)
        scene_data=[]
        for s in sorted({r["scene"] for r in lhs}):
            a=[(x,y) for x,y in zip(lhs,rhs) if x["scene"]==s]
            assert all((x["spl"] is None)==(y["spl"] is None) for x,y in a)
            delta=[x["spl"]-y["spl"] for x,y in a if x["spl"] is not None]
            scene_data.append([sum(x["success"]-y["success"] for x,y in a),len(a),sum(delta),len(delta)])
        a=np.array(scene_data)
        rng=np.random.default_rng(20261126)
        b=a[rng.integers(len(a),size=(20000,len(a)))].sum(1)
        paired=np.percentile(b[:,0]/b[:,1],[2.5,97.5])
        valid=b[:,3]>0
        paired_spl=np.percentile(b[valid,2]/b[valid,3],[2.5,97.5])
        pairtable.append(dict(mode=mode,grid_only=gain,skeleton_only=loss,net=gain-loss,
                              sr_diff=(gain-loss)/len(ks),sr_low=paired[0],sr_high=paired[1],
                              spl_diff=a[:,2].sum()/a[:,3].sum(),spl_low=paired_spl[0],spl_high=paired_spl[1]))
    write_csv(out/"methods.csv",summary)
    write_csv(out/"scene-method.csv",by_scene)
    write_csv(out/"paired.csv",pairtable)
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main(sys.argv[1])

