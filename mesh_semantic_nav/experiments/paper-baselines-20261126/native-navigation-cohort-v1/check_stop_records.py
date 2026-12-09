"""Read durable episodes only. Never expose results, public viewpoints or routes to the agent."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import math
import stop_population as pops

def stable(rows):
    return [(s["action"], s["proposed"], s["text"]) for s in rows]

def audit(dataset):
    root=pops.ROOT / "stopwatch" / dataset
    keys, full = set(pops.keys(dataset,"pilot")), set(pops.keys(dataset,"full"))
    rows=[]; agreements=[]
    for path in sorted((root/"stop-runs").glob("*/*.json.gz")):
        with gzip.open(path, "rt") as f: r=json.load(f)
        key=r["key"]
        assert key in full and path.parent.name+"/"+path.name[:-8] == key
        assert len(r["positions"]) == len(r["steps"])+1
        assert 0 < len(r["steps"]) <= 500
        last=r["steps"][-1]["action"]
        assert last==0 or len(r["steps"])==500
        assert r["success"] == int(last==0 and r["final"] is not None and r["final"]<.1)
        if r["initial"] is not None and r["initial"] > 0:
            spl=r["success"]*r["initial"]/max(r["initial"],r["length_m"])
            assert abs(spl-r["spl"])<1e-4
        rows.append(dict(key=key,pilot=key in keys,success=r["success"],spl=r["spl"],steps=len(r["steps"]),
                         final_action=last,ever_reached=r["first_entry"] is not None,meters=r["length_m"]))
        ref=pops.E/"matched-hov-stopwatch-v1/stop-runs"/(key+".json.gz")
        if dataset == "hssd" and ref.exists():
            with gzip.open(ref,"rt") as f: old=json.load(f)
            step_same=stable(old["steps"])==stable(r["steps"])
            traj_same=old["positions"]==r["positions"]
            agreements.append(dict(key=key,old_steps=len(old["steps"]),new_steps=len(r["steps"]),
                                   identical_actions_and_perception=step_same,identical_positions=traj_same))
    pilot=sum(row["pilot"] for row in rows)
    out=dict(dataset=dataset,complete=len(rows),pilot_completed=pilot,pilot_expected=len(keys),full_expected=len(full),
             valid_spl=sum(row["spl"] is not None for row in rows),successes=sum(row["success"] for row in rows),
             gate=(root/"stop-pilot-passed.json").exists(),legacy_replay=agreements)
    if rows:
        s=root/"trajectory-index.csv"
        with tempfile.NamedTemporaryFile("w",dir=root,delete=False,newline="") as f:
            writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows);tmp=Path(f.name)
        tmp.replace(s)
    return out

if __name__=="__main__":
    for dataset in ["hssd","mp3d"]:
        print(json.dumps(audit(dataset)))

