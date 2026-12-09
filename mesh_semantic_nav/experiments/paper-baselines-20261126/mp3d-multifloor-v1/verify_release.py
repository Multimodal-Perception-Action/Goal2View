"""Independent pairing and distance checks against the frozen official-score release."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
old=root.parent/"mp3d-objectnav-transfer-v1"
manifest=json.loads((root/"manifest.json").read_bytes())
for name,digest in manifest["hashes"].items():
    assert hashlib.sha256((root.parent/name).read_bytes()).hexdigest()==digest
with (old/"paired-release/episodes.csv").open(encoding="utf-8-sig") as f:
    baseline={r["scene"]+"/"+r["episode"]:r for r in csv.DictReader(f) if r["method"]=="dual"}
with (root/"full-episodes.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len({r["key"] for r in rows})==len(baseline)==2195
new_fail=collections.Counter()
lost=collections.Counter()
terminal_fail=collections.Counter()
changed_height=collections.Counter()
distances=[]
scene_counts=collections.defaultdict(lambda:collections.Counter())
for row in rows:
    key=row["key"];scene,episode=key.split("/")
    base=baseline[key]
    r=json.loads((root/"runs"/(key+".json")).read_bytes())
    assert r["group"]==manifest["tasks"][scene][episode]
    assert r["category"]==base["category"]
    assert r["old_success"]==int(base["success"]) and r["old_spl"]==float(base["spl"])
    assert int(row["success"])==r["success"] and float(row["spl"])==r["spl"]
    assert r["steps"]==len(r["positions"])-1==len(r["actions"]) and 1<=r["steps"]<=500
    actual=sum(math.sqrt(sum((a-b)**2 for a,b in zip(p,q))) for p,q in zip(r["positions"],r["positions"][1:]))
    assert abs(actual-r["length_m"])<.0001
    assert r["success"]==int(r["actions"][-1]=="stop" and r["final"] is not None and r["final"]<.1)
    if r["initial"]>0:assert abs(r["spl"]-r["success"]*r["initial"]/max(r["initial"],actual))<.0001
    distances.append(r["spl"]-r["old_spl"])
    status=r["stop"] or "step_limit"
    if not r["success"]:new_fail[status]+=1
    if r["old_success"]>r["success"]:lost[status]+=1
    if r["group"]!="remaining" and not r["success"]:terminal_fail[status]+=1
    travel=max(x[1] for x in r["positions"])-min(x[1] for x in r["positions"])
    if travel>=1.5:changed_height["all"]+=1;changed_height["success"]+=r["success"]
    sc=scene_counts[scene]
    sc["n"]+=1;sc["old"]+=r["old_success"];sc["new"]+=r["success"];sc["gained"]+=r["success"]>r["old_success"];sc["lost"]+=r["success"]<r["old_success"]
summary={"tasks_verified":len(rows),"mean_paired_spl_difference":mean(distances),"failures_by_termination":new_fail,"losses_by_termination":lost,"remaining_failures_in_replay":terminal_fail,"actual_height_range_ge_1_5m":changed_height,"scenes":dict(scene_counts)}
(root/"verification.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
