"""Validate post-run candidate labels while the two original experiments continue."""
import concurrent.futures as futures
import csv
import fcntl
import gzip
import itertools
import json
import subprocess
import time
from collections import Counter

from common import DATASETS, E, ROOT, manifest, result, save
from paired_metrics import report, write_csv


def label_file(ds,key):
    return ROOT/"pools-exact"/"labels"/ds/(key+".json.gz")


def worker(ds,scene,phase):
    log = ROOT/"pools-exact"/"logs"/(ds+"-"+scene+"-"+phase+".log")
    with log.open("a") as f:
        subprocess.run(["nice","-n","12","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                        str(ROOT/"exact_labels.py"), ds,scene,phase],stdout=f,stderr=subprocess.STDOUT,check=True)


def summarize(phase):
    out = ROOT/"pools-exact"/"readout"
    out.mkdir(exist_ok=True)
    counts = {}
    for ds in DATASETS:
        tally = Counter()
        source = ROOT/"pools"/"readout"/(ds+"-"+phase+".csv")
        with source.open() as f:
            rows = list(csv.DictReader(f))
        key = None
        for row in rows:
            if row["key"] != key:
                key = row["key"]
                overlay = json.loads(gzip.decompress(label_file(ds,key).read_bytes()))
                assert overlay["key"] == key
                for p in overlay["pools"].values():
                    tally["added_point_labels_across_episodes"] += p["added"]
                    tally["removed_point_labels_across_episodes"] += p["removed"]
                    tally["pools_with_any_changed_point"] += bool(p["added"]+p["removed"])
            name, method = row["group"].split("/")
            p = overlay["pools"][name]
            assert row["digest"] == p["digest"]
            available = int(bool(p["indices"]))
            selected = p["selected"][method]
            assert selected <= available
            tally["method_rows_with_changed_available"] += available != int(row["available"])
            tally["method_rows_with_changed_selected"] += selected != int(row["selected"])
            row["available"], row["selected"] = available, selected
        write_csv(out/(ds+"-"+phase+".csv"),rows)
        counts[ds] = dict(tally)
    report("pools",phase,out)
    save(out/(phase+"-corrections.json"),counts)
    save(out.parent/(phase+"-passed.json"),{"datasets":list(DATASETS),"scoring":"direct full official view set"})
    print(phase, counts, flush=True)


def main():
    folder = ROOT/"pools-exact"
    (folder/"logs").mkdir(parents=True,exist_ok=True)
    lock = (folder/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for phase in ("pilot","full"):
        groups = [(ds,s,list(ids)) for ds in DATASETS for s,ids in manifest(ds)[phase].items()]
        active = {}
        with futures.ThreadPoolExecutor(5) as pool:
            while groups or active:
                for job in list(active):
                    if job.done():
                        job.result()
                        del active[job]
                for ds,s,ids in list(groups):
                    if len(active) >= 5: break
                    if all(result("pools",ds,s+"/"+i).exists() for i in [ids[-1],*ids[:-1]]):
                        job = pool.submit(worker,ds,s,phase)
                        active[job] = ds,s
                        groups.remove((ds,s,ids))
                if groups or active:
                    time.sleep(10)
        while not (ROOT/"pools"/(phase+"-passed.json")).exists():
            time.sleep(5)
        summarize(phase)


if __name__ == "__main__":
    main()

