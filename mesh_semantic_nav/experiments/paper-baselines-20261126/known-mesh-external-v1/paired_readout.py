"""Audit and export final paired results. Require every frozen ID exactly once."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT=Path(__file__).resolve().parent
DEST=ROOT/"readout"
METHODS=("ok_robot","bim_view","mapg_near","dual_view")
def main():
    DEST.mkdir(exist_ok=True)
    summaries=[]
    pairs=[]
    scenes=[]
    rows=[]
    for dataset,expected in (("hssd",1248),("mp3d",2195)):
        freeze=(ROOT/("freeze-"+dataset+".json")).read_bytes()
        assert (ROOT/"mapg_component"/("freeze-"+dataset+".json")).read_bytes()==freeze
        doc=json.loads(freeze)
        keys={scene+"/"+idx for scene,items in doc["full"].items() for idx in items}
        assert len(keys)==expected
        for base in (ROOT,ROOT/"mapg_component"):
            summary=json.loads((base/"results"/dataset/"full-summary.json").read_bytes())
            assert summary["episodes"]==expected and summary["freeze_sha256"]==hashlib.sha256(freeze).hexdigest()
            present={f.parent.name+"/"+f.stem for f in (base/"results"/dataset).glob("*/*.json")}
            assert keys==present
        drows=[]
        for key in sorted(keys):
            files=[base/"results"/dataset/(key+".json") for base in (ROOT,ROOT/"mapg_component")]
            a,b=[json.loads(f.read_bytes()) for f in files]
            for field in ("key","category","instance","pool","initial"):
                assert a[field]==b[field],(key,field)
            methods={**a["methods"],**b["methods"]}
            sample=dict(dataset=dataset,key=key,scene=key.split("/")[0],category=a["category"],
                        instance=a["instance"],candidate_count=a["pool"],initial=a["initial"])
            start=methods[METHODS[0]]["positions"][0]
            for m in METHODS:
                r=methods[m]
                assert r["positions"][0]==start
                assert len(r["positions"])==len(r["actions"])+1
                assert r["success"]==int(r["actions"][-1]==0 and r["final"] is not None and r["final"]<.1)
                if a["initial"] is not None and a["initial"]>0:
                    assert abs(r["spl"]-r["success"]*a["initial"]/max(a["initial"],r["length_m"]))<1e-4
                for k in ("success","spl","length_m","reason","final"):
                    sample[m+"_"+k]=r[k]
                sample[m+"_steps"]=len(r["actions"])
                sample[m+"_endpoint"]=json.dumps(r["endpoint"])
                sample[m+"_residual_m"]=(math.dist(r["positions"][-1],r["endpoint"])
                                          if r["endpoint"] is not None else None)
            drows.append(sample)
        for scene in sorted(set(x["scene"] for x in drows)):
            subset=[x for x in drows if x["scene"]==scene]
            for m in METHODS:
                spl=[r[m+"_spl"] for r in subset if r[m+"_spl"] is not None]
                scenes.append(dict(dataset=dataset,scene=scene,method=m,total=len(subset),hits=sum(r[m+"_success"] for r in subset),
                                   spl_n=len(spl),spl=statistics.mean(spl) if spl else None))
        for m in METHODS:
            spl=[r[m+"_spl"] for r in drows if r[m+"_spl"] is not None]
            hits=sum(r[m+"_success"] for r in drows)
            summaries.append(dict(dataset=dataset,method=m,total=expected,hits=hits,sr=hits/expected,
                             spl_n=len(spl),spl=statistics.mean(spl),
                             no_endpoint=sum(r[m+"_reason"]=="no_endpoint" for r in drows),
                             step_limit=sum(r[m+"_reason"]=="step_limit" for r in drows),
                             timeout_within_15cm_of_selected=sum(r[m+"_reason"]=="step_limit"
                                 and r[m+"_residual_m"] is not None and r[m+"_residual_m"]<=.15
                                 for r in drows)))
            if m=="dual_view":continue
            p=Counter((r[m+"_success"],r["dual_view_success"]) for r in drows)
            pairs.append(dict(dataset=dataset,external=m,both=p[(1,1)],external_only=p[(1,0)],
                              dual_only=p[(0,1)],neither=p[(0,0)]))
        rows.extend(drows)
    for name,records in (("summary",summaries),("paired",pairs),("by-scene",scenes),("by-episode",rows)):
        dest=DEST/(name+".csv")
        with dest.with_suffix(".tmp").open("w",newline="") as fh:
            writer=csv.DictWriter(fh,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        dest.with_suffix(".tmp").replace(dest)
    print(json.dumps(summaries))
if __name__=="__main__":main()
