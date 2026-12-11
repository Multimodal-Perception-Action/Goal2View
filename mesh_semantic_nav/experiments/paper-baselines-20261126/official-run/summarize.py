"""Summarize only complete matched evaluation runs and verify their shared starts."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def load_method(path):
    rows = {}
    for filename in path.glob("*/*.json"):
        r = json.loads(filename.read_bytes())
        if r["key"] in rows:
            raise ValueError(f"Repeated key: {r['key']}")
        rows[r["key"]] = r
    return rows


def scores(rows):
    return dict(episodes=len(rows), successes=sum(int(r["success"]) for r in rows),
                SR=mean(r["success"] for r in rows), SPL=mean(r["spl"] for r in rows))


def summarize(exp, split, publish):
    run = exp / "official-run/paired-v1" / split
    expected = (set((exp / "frozen/smoke-ids.txt").read_text().splitlines())
                if split == "pilot" else
                {r["key"] if "key" in r else str(r["scene_id"])+"/"+str(r["episode_id"])
                 for line in (exp / "frozen/policy-inputs.jsonl").read_text().splitlines()
                 for r in [json.loads(line)]})
    methods = {m:load_method(run / m) for m in ["official","dual"]}
    result = {"split":split,"expected":len(expected),"completed":{m:len(v) for m,v in methods.items()}}
    if any(set(v) != expected for v in methods.values()):
        print(json.dumps(result))
        return False
    rows = []
    for key in sorted(expected):
        a, b = [m[key] for m in methods.values()]
        assert a["seed"] == b["seed"] and a["category"] == b["category"]
        assert a["positions"][0] == b["positions"][0]
        assert abs(a["initial_geodesic"] - b["initial_geodesic"]) < 1e-4
        row = dict(key=key, category=a["category"], initial_geodesic=a["initial_geodesic"])
        for method, r in zip(methods.keys(), [a,b]):
            for k in ("success","spl","steps","last_action","length_m","final_geodesic"):
                row[method+"_"+k] = r[k]
        rows.append(row)
    result["scores"] = {m:scores(list(v.values())) for m,v in methods.items()}
    result["scenes"] = {scene:{m:scores([r for k,r in v.items() if k.split("/")[0]==scene])
                                for m,v in methods.items()}
                         for scene in sorted({x.split("/")[0] for x in expected})}
    result["paired"] = {label:sum((r["official_success"],r["dual_success"]) == pair for r in rows)
                        for label,pair in {"both":(1,1),"only_official":(1,0),
                                           "only_dual":(0,1),"neither":(0,0)}.items()}
    if publish:
        with (run / "per-episode.csv").open("w", newline="") as out:
            w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        (run / "summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("experiment",type=Path)
    p.add_argument("split",choices=["pilot","full"])
    p.add_argument("--publish",action="store_true")
    args=p.parse_args()
    raise SystemExit(0 if summarize(args.experiment,args.split,args.publish) else 2)
