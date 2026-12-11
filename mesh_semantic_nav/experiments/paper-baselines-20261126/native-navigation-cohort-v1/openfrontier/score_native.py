"""Summarize only actual completed native episodes; report missing and nonfinite metrics separately."""
import argparse, csv, json, math
from pathlib import Path
from cohort_io import HERE, keys, store

p=argparse.ArgumentParser()
p.add_argument("dataset",choices=["mp3d","hssd"])
p.add_argument("phase",choices=["pilot","full"])
args=p.parse_args()
target=HERE/"native-results"/args.dataset/args.phase
rows=[]
errors=[]
for s,episodes in keys(args.dataset,args.phase).items():
    for i in episodes:
        path=target/s/(i+".json")
        if not path.is_file():
            if path.with_suffix(".error.json").is_file(): errors.append(s+"/"+i)
            continue
        r=json.loads(path.read_text())
        assert r["key"]==s+"/"+i and r["run_state"]=="completed"
        assert 1<=len(r["actions"])<=500 and len(r["positions"])==len(r["actions"])+1
        rows.append(dict(key=r["key"],success=r["success"],spl=r["spl"],actions=len(r["actions"]),
                         category=r["category"],length_m=r["path_length"],stop_reason=r["stop_reason"]))
n=sum(map(len,keys(args.dataset,args.phase).values()))
spl=[r["spl"] for r in rows if r["spl"] is not None and math.isfinite(r["spl"])]
result=dict(dataset=args.dataset,phase=args.phase,expected=n,completed=len(rows),errors=errors,
            missing=n-len(rows),sr=None,spl=None,finite_spl=len(spl))
if len(rows)==n:
    result["sr"]=sum(r["success"] for r in rows)/n
    result["spl"]=sum(spl)/len(spl) if spl else None
if rows:
    target.mkdir(exist_ok=True,parents=True)
    with (target/"episode-metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
store(HERE/"score-status"/args.dataset/(args.phase+".json"),result)
print(json.dumps(result))
