"""Read the frozen evaluation artifacts and export paired diagnostics."""
import csv
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ["E"])
OUT = Path(__file__).resolve().parent
TABLE = ROOT / "external-four-v1/results/paired-1248.csv"


def paths(key):
    scene, episode = key.split("/")
    dual = ROOT / "official-run/paired-v1/full/dual" / (key + ".json")
    if not dual.exists():
        dual = ROOT / "official-run/input-audit" / scene / "undefined-runs/dual" / (episode + ".json")
    return {"dual": dual, "hov": ROOT / "external-four-v1/runs/hovsg/full" / (key + ".json")}


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_table():
    with TABLE.open() as f:
        return list(csv.DictReader(f))


def main():
    rows, common = [], []
    original = hashlib.sha256()
    baseline = {}
    for file in [TABLE, ROOT / "dual_map/hssd_policy.py", ROOT / "external-four-v1/hov_policy.py",
                 ROOT / "external-four-v1/evaluate.py", ROOT / "official-run/paired_eval.py"]:
        baseline[str(file.relative_to(ROOT))] = hashlib.sha256(file.read_bytes()).hexdigest()
    for r in load_table():
        key = r["key"]
        pair = {}
        for method, path in paths(key).items():
            blob = path.read_bytes()
            original.update(key.encode() + method.encode() + hashlib.sha256(blob).digest())
            pair[method] = json.loads(blob)
        d, h = pair["dual"], pair["hov"]
        for obj in (d,h):
            if "length_m" not in obj:
                obj["length_m"] = sum(math.dist(a,b) for a,b in zip(obj["positions"],obj["positions"][1:]))
        assert all(x["key"] == key for x in (d,h))
        assert d["category"] == h["category"] and d["seed"] == h["seed"]
        assert d["positions"][0] == h["positions"][0] and d["initial_geodesic"] == h["initial_geodesic"]
        assert float(r["dual_SR"]) == d["success"] and float(r["hovsg_SR"]) == h["success"]
        assert len(d["positions"]) == len(d["actions"])+1 and len(h["positions"]) == len(h["actions"])+1
        group = {(1,1):"both",(1,0):"dual_only",(0,1):"hov_only",(0,0):"neither"}[d["success"],h["success"]]
        row = dict(key=key,category=d["category"],group=group,initial_m=d["initial_geodesic"],
                   dual_length_m=d["length_m"],hov_length_m=h["length_m"],hov_minus_dual_m=h["length_m"]-d["length_m"],
                   dual_spl=d["spl"],hov_spl=h["spl"],dual_steps=d["steps"],hov_steps=h["steps"],
                   dual_final_m=d["final_geodesic"],hov_final_m=h["final_geodesic"],
                   dual_stop=d.get("stop_reason"),hov_stop=h.get("stop_reason"))
        rows.append(row)
        if group == "both": common.append(row)
    baseline["paired_episode_artifacts_combined_sha256"]=original.hexdigest()
    freeze = OUT/"input_hashes.json"
    if freeze.exists(): assert json.loads(freeze.read_text())==baseline
    else: freeze.write_text(json.dumps(baseline,indent=2))
    write_csv("all_1248.csv",rows)
    write_csv("common_808.csv",common)
    valid=[r for r in rows if r["dual_spl"] is not None and r["hov_spl"] is not None]
    assert sum((r["dual_spl"] is None)!=(r["hov_spl"] is None) for r in rows)==0
    s={"counts":dict(Counter(r["group"] for r in rows)),"valid_spl":len(valid),
       "num_scenes":len(set(r["key"].split("/")[0] for r in rows)),"groups":{}}
    for g in s["counts"]:
        a=[r for r in valid if r["group"]==g]
        st={}
        for m in ("dual","hov"):
            st[m+"_sum_spl"]=sum(r[m+"_spl"] for r in a)
            st[m+"_mean_spl"]=statistics.mean(r[m+"_spl"] for r in a)
        st["contribution_dual_minus_hov"]=(st["dual_sum_spl"]-st["hov_sum_spl"])/len(valid)
        s["groups"][g]=st
    for m in ("dual","hov"):
        s[m+"_spl"]=statistics.mean(r[m+"_spl"] for r in valid)
        x=[r[m+"_length_m"] for r in common]
        s[m+"_common_length"]=dict(total=sum(x),mean=statistics.mean(x),median=statistics.median(x))
    dl=[r["hov_minus_dual_m"] for r in common]
    s["comparison_1cm"]={"dual_shorter":sum(x>.01 for x in dl),"hov_shorter":sum(x<-.01 for x in dl),
                         "tie":sum(abs(x)<=.01 for x in dl),"median_hov_minus_dual":statistics.median(dl)}
    s["only_stop_reasons"]={z:dict(Counter(r[("hov" if z=="dual_only" else "dual")+"_stop"] for r in rows if r["group"]==z)) for z in ("dual_only","hov_only")}
    (OUT/"archived_summary.json").write_text(json.dumps(s,indent=2))
    print(json.dumps(s,indent=2))


if __name__=="__main__": main()
