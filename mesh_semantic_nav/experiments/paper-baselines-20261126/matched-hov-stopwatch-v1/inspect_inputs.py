import json
from pathlib import Path
d=Path(__file__).resolve().parent
obj=json.loads((d/"data/vocab/semantic_540.json").read_bytes())
members=json.loads((d/"data/vocab/within_class_members.json").read_bytes())["classes"]
for goal in ["chair","bed","toilet","couch","potted plant","tv"]:
    print(goal,"direct",goal in obj["categories"],"member",[k for k,cls in members.items() if any(x["label"]==goal for x in cls["members"])])
print("related canonical classes",[v for v in obj["categories"] if any(t in v for t in ["plant","television","tv","monitor","sofa"])])

