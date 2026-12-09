from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths_run import *
from concurrent.futures import ThreadPoolExecutor
import subprocess

def work(scene):
    with (ROOT/"logs"/("alternatives-"+scene+".log")).open("a") as f:
        subprocess.run(["nice","-n","12","bash",str(E/"mp3d-objectnav-transfer-v1/stage.sh"),
                        str(ROOT/"audit/alternatives.py"),scene],check=True,stdout=f,stderr=subprocess.STDOUT)
    with (ROOT/"audit"/(scene+".csv")).open() as f:return list(csv.DictReader(f))

if __name__=="__main__":
    with ThreadPoolExecutor(4) as q:groups=list(q.map(work,jobs("mp3d","diagnose")))
    rows=[r for g in groups for r in g]
    assert len(rows)==43
    dump_csv(ROOT/"alternatives-43.csv",rows)
    print("within shortlist:",sum(r["recoverable_by_valid_selection"]=="True" for r in rows),"of 43",flush=True)

