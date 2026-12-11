"""Stage-level contrasts and common-success path lengths, paired by episode and clustered by scene."""
import csv
import itertools
import math
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
CONTRASTS=(("A","B"),("C","D"),("A","C"),("B","D"))
def effect(rows):
    if not rows:return None
    n=len(rows); common=[r for r in rows if r[0] and r[1]]
    spl=[b-a for _,_,a,b,_,_ in rows if a is not None and b is not None]
    return dict(episodes=n,left_only=sum(a>b for a,b,*_ in rows),right_only=sum(b>a for a,b,*_ in rows),
                sr_diff=sum(b-a for a,b,*_ in rows)/n,paired_spl_n=len(spl),
                spl_diff=statistics.mean(spl) if spl else None,common_success=len(common),
                common_left_m=statistics.mean(r[4] for r in common) if common else None,
                common_right_m=statistics.mean(r[5] for r in common) if common else None)
def bootstrap(per_scene):
    sums=[]
    for rows in per_scene.values():
        spl=[b-a for _,_,a,b,_,_ in rows if a is not None and b is not None]
        common=[r for r in rows if r[0] and r[1]]
        sums.append((len(rows),sum(b-a for a,b,*_ in rows),
                     len(spl),sum(spl),len(common),sum(r[5]-r[4] for r in common)))
    rng=random.Random(20261127)
    draws=[[],[],[]]
    for _ in range(10000):
        sample=[sums[rng.randrange(len(sums))] for __ in sums]
        n,hits,m,spl,s,path=map(sum,zip(*sample))
        draws[0].append(hits/n)
        if m:draws[1].append(spl/m)
        if s:draws[2].append(path/s)
    def ci(values):
        values.sort()
        return [values[int(q*(len(values)-1))] for q in (.025,.975)] if values else None
    return dict(zip(("sr_diff_ci","spl_diff_ci","common_length_diff_ci"),map(ci,draws)))
def summary(ds,phase):
    base=ROOT/"readout"
    with (base/(ds+"-"+phase+".csv")).open() as stream:
        records=list(csv.DictReader(stream))
    data=defaultdict(dict)
    for r in records:data[(r["scene"],r["key"])][r["method"]]=r
    details=[]; report={}
    for left,right in CONTRASTS:
        paired=defaultdict(list)
        for (scene,key),methods in data.items():
            a,b=methods[left],methods[right]
            if left+right in ("AB","CD"):assert a["digest"]==b["digest"]
            paired[scene].append([int(a["hit"]),int(b["hit"]),float(a["spl"]) if a["spl"] else None,
                                  float(b["spl"]) if b["spl"] else None,float(a["length_m"]),float(b["length_m"])])
        name=left+right
        for scene,rows in paired.items():
            details.append(dict(contrast=name,scene=scene,**effect(rows)))
        report[name]=dict(**effect(list(itertools.chain.from_iterable(paired.values()))),**bootstrap(paired))
    with (base/(ds+"-"+phase+"-scenes.csv")).open("w",newline="") as out:
        writer=csv.DictWriter(out,details[0].keys());writer.writeheader();writer.writerows(details)
    (base/(ds+"-"+phase+"-contrasts.json")).write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    for name in ("hssd","mp3d"):
        summary(name,sys.argv[1])

