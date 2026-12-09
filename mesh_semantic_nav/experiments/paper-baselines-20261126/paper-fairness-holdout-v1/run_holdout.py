"""Run the prospectively registered two-policy comparison in new buildings."""
import concurrent.futures
import csv
import fcntl
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATEGORY = ROOT.parent/"known-category-factor-v1"
DATASET = "hssd-holdout"
os.environ["CATEGORY_FACTOR_ADAPTER"] = "independent_input"
FROZEN = json.loads((ROOT/"holdout-frozen.json").read_bytes())["tasks"]

def verify(s,ids):
    from run_factor import record, validate_run
    result = []
    for i in ids:
        x = json.loads(gzip.decompress(record(DATASET, s+"/"+i).read_bytes()))
        assert set(x["methods"]) == {"B","D"} and x["key"] == s+"/"+i
        assert x["pools"]["habitat"]["eligible_ids"] == x["pools"]["dual"]["eligible_ids"]
        row = dict(scene=s, task=i)
        for key, pool in (("B","habitat"),("D","dual")):
            run = x["methods"][key]
            validate_run(run, x["initial"])
            p = x["pools"][pool]
            assert run["digest"] == p["digest"] and len(p["points"]) == len(p["owners"]) <= 256
            row.update({key+"_hit":run["success"],key+"_spl":run["spl"] if x["initial"] and x["initial"]>0 else None,
                        key+"_path":run["length_m"],key+"_candidates":len(p["points"]),
                        key+"_has_good":int(bool(p["good_indices"])),key+"_selected":int(run["selected"])})
        result.append(row)
    return result

def worker(s,phase):
    import run_factor
    groups={k:run_factor.GROUPS[k] for k in ("B","D")}
    run_factor.run(DATASET,s,phase,groups=groups)
    verify(s,FROZEN[s][:1] if phase=="pilot" else FROZEN[s])

def spawn(s,phase):
    if phase=="pilot":
        while not (ROOT/"assets"/s/"ready.json").is_file():
            time.sleep(20)
    with (ROOT/("run-"+s+"-"+phase+".log")).open("a") as log:
        subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),s,phase],stdout=log,stderr=log,check=True)
    print("VERIFIED",s,phase,flush=True)

def run_all():
    lock=(ROOT/"runner.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for phase in ["pilot","full"]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as q:
            for f in concurrent.futures.as_completed([q.submit(spawn,s,phase) for s in FROZEN]):
                f.result()
        (ROOT/(phase+"-passed.json")).write_text(json.dumps({"phase":phase,"scenes":sorted(FROZEN)}))
    rows = [row for s,ids in FROZEN.items() for row in verify(s,ids)]
    with (ROOT/"paired.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,rows[0].keys());w.writeheader();w.writerows(rows)

if __name__=="__main__":
    sys.path.insert(0,str(CATEGORY))
    if len(sys.argv)==3:worker(*sys.argv[1:])
    else:run_all()

