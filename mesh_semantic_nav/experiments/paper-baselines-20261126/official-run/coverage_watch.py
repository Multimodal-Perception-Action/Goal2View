"""Recover full scenes interrupted by undefined initial metrics, without changing policy or scores."""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from statistics import mean
from scene_scope import scoped_assets


def write_report(root, expected):
    scripts=root/"official-run"
    rows=[]
    for key in sorted(expected):
        scene, ep=key.split("/")
        pair={}
        for m in ("official","dual"):
            regular=scripts/"paired-v1/full"/m/scene/(ep+".json")
            audit=scripts/"input-audit"/scene/"undefined-runs"/m/(ep+".json")
            present=[p for p in (regular,audit) if p.is_file()]
            if not present:
                break
            if len(present)!=1:
                raise ValueError("Conflicting records for "+key+" "+m)
            r=json.loads(present[0].read_bytes())
            assert r["key"]==key and r["method"]==m
            pair[m]=r
        if len(pair)!=2:
            continue
        a,b=pair.values()
        assert a["positions"][0]==b["positions"][0] and a["seed"]==b["seed"]
        d1,d2=a["initial_geodesic"],b["initial_geodesic"]
        assert (d1 is None and d2 is None) or (d1 is not None and d2 is not None and abs(d1-d2)<1e-4)
        rows.append(dict(key=key,category=a["category"],initial_geodesic=d1,
                         status=a.get("status","finite"),
                         official_success=a["success"],dual_success=b["success"],
                         official_spl=a["spl"],dual_spl=b["spl"]))
    base=scripts/"paired-v1/full"
    report=dict(expected=len(expected),paired=len(rows),
                undefined_native_spl={m:sum(r[m+"_spl"] is None for r in rows) for m in ("dual","official")})
    out=base/"coverage-status.json"
    if len(rows)==len(expected):
        for m in ("dual","official"):
            sr=[r[m+"_success"] for r in rows]
            spl=[r[m+"_spl"] for r in rows if r[m+"_spl"] is not None]
            assert all(x in (0.,1.) for x in sr)
            report[m]=dict(SR_all=mean(sr),successes=int(sum(sr)),SPL_defined=mean(spl) if spl else None,
                           SPL_denominator=len(spl),SPL_all=mean(spl) if len(sr)==len(spl) else None)
        with (base/"all-original-episodes.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    temp=out.with_suffix(".tmp")
    temp.write_text(json.dumps(report,indent=2))
    temp.replace(out)
    return len(rows)==len(expected)


def main():
    root=Path(os.environ["E"])
    scripts=root/"official-run"
    runs=scripts/"paired-v1/full"
    lock=(runs/"coverage-watch.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    expected={json.loads(s)["key"] for s in (root/"frozen/policy-inputs.jsonl").read_text().splitlines()}
    finished=set()
    while not write_report(root,expected):
        for logfile in sorted(runs.glob("*-official.log"))+sorted(runs.glob("*-dual.log")):
            scene=logfile.name.split("-")[0]
            if scene in finished or "Invalid initial geodesic" not in logfile.read_text(errors="replace"):
                continue
            output=scripts/"input-audit"/scene
            expected_scene={k.split("/")[1] for k in expected if k.split("/")[0]==scene}
            if all(({p.stem for p in (runs/m/scene).glob("*.json")} |
                    {p.stem for p in (output/"undefined-runs"/m).glob("*.json")})==expected_scene
                   for m in ("official","dual")):
                finished.add(scene)
                continue
            output.mkdir(parents=True,exist_ok=True)
            with (output/"recovery.log").open("ab") as log:
                def run(*args):
                    subprocess.run([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True)
                if not (output/"benchmark-static.json").exists():
                    run(scripts/"audit_distances.py",scene)
                # Idempotent on per-episode records; the pilot is immutable.
                for m in ("dual","official"):
                    rows=json.loads((output/"benchmark-static.json").read_bytes())
                    if any(r["runtime"] is not None and r["runtime"]>0 for r in rows):
                        run(scripts/"finish_valid.py","--scene",scene,"--method",m,"--split","full",
                            "--assets",scoped_assets(scene),"--maps",root/"dual_map/full_semantic_maps_v1")
                    run(scripts/"undefined_episodes.py",scene,"--method",m)
            finished.add(scene)
            print("Recovered original scene manifest",scene,flush=True)
        time.sleep(30)


if __name__=="__main__":
    main()
