"""Sensitivity to grouping two HSSD scene variants under their shared base building."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
def compute(name,d,records):
    buckets=defaultdict(list)
    for key,a,b in records:
        scene=key.split("/")[0]
        building=scene.split("_")[0] if d=="hssd" else scene
        buckets[building].append((a,b))
    arr=[]
    for scene,items in sorted(buckets.items()):
        arr.append([len(items),sum(b[0]-a[0] for a,b in items),
                    sum(a[1] is not None and b[1] is not None for a,b in items),
                    sum(b[1]-a[1] for a,b in items if a[1] is not None and b[1] is not None)])
    arr=np.asarray(arr)
    rng=np.random.default_rng(20261127)
    sims=arr[rng.integers(len(arr),size=(10000,len(arr)))].sum(1)
    totals=arr.sum(0)
    def interval(part,base):
        samples=sims[:,part]/sims[:,base]
        return [totals[part]/totals[base],*np.quantile(samples,[.025,.975])]
    return [name,d,len(arr),int(totals[0]),*interval(1,0),int(totals[2]),*interval(3,2)]
def go():
    results=[]
    for d in ("hssd","mp3d"):
        path=E/"known-category-factor-v1/readout"/(d+"-full-paired.csv")
        with path.open(newline="") as f:
            terms=[(r["key"],(int(r["b"]),float(r["spl_b"]) if r["spl_b"] else None),(int(r["d"]),float(r["spl_d"]) if r["spl_d"] else None)) for r in csv.DictReader(f)]
        results.append(compute("D minus B",d,terms))
    with (ROOT/"building-confidence.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["contrast","dataset","buildings","n","sr_diff","sr_lo","sr_hi","spl_n","spl_diff","spl_lo","spl_hi"]);w.writerows(results)
if __name__=="__main__":go()

