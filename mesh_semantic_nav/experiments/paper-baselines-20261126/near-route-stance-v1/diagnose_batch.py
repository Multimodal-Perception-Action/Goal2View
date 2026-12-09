from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import subprocess
from paths_run import *


def worker(scene):
    with (ROOT/"logs"/("diagnose-"+scene+".log")).open("a") as log:
        subprocess.run(["nice","-n","8","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                        str(ROOT/"replay_gate.py"),scene],stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    (ROOT/"logs").mkdir(exist_ok=True)
    save(ROOT/"cohort.json",cohort())
    with ThreadPoolExecutor(8) as q:list(q.map(worker,jobs("mp3d","diagnose")))
    rows=[json.loads((ROOT/"diagnosis"/(k+".json")).read_bytes()) for k in cohort()["diagnose"]]
    dump_csv(ROOT/"diagnosis-43.csv",rows)
    summary={"n":len(rows),"reasons":dict(Counter(r["reason"] for r in rows)),
             "mapg_within_step_and_passed":sum(r["within_one_step"] and r["reason"]!="visibility_gate" for r in rows)}
    save(ROOT/"diagnosis-passed.json",summary)
    print(summary,flush=True)

