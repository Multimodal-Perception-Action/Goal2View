"""Verify the frozen pilot first, then schedule one actual unlinked rollout per validation ID."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def verify_pilot(root):
    area=root/"official-run"
    keys=(root/"frozen/smoke-ids.txt").read_text().splitlines()
    records=[]
    for key in keys:
        a=json.loads((area/"paired-v1/pilot/dual"/(key+".json")).read_bytes())
        b=json.loads((area/"association-ablation-v1/pilot"/(key+".json")).read_bytes())
        assert a["key"]==b["key"]==key and a["positions"][0]==b["positions"][0]
        assert a["initial_geodesic"]==b["initial_geodesic"] and a["seed"]==b["seed"]
        records.append({"key":key,"sr_on":a["success"],"sr_off":b["success"],"spl_on":a["spl"],
                        "spl_off":b["spl"],"same_actions":a["actions"]==b["actions"],
                        "same_positions":a["positions"]==b["positions"]})
    (area/"association-ablation-v1/pilot-pairs.json").write_text(json.dumps(records,indent=2))


def main():
    root=Path(os.environ["E"])
    scripts=root/"official-run"
    area=scripts/"association-ablation-v1"
    lock=(area/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify_pilot(root)
    scenes={}
    for line in (root/"frozen/policy-inputs.jsonl").read_text().splitlines():
        q=json.loads(line)
        scenes.setdefault(q["scene"],set()).add(q["episode"])
    for scene,ids in sorted(scenes.items()):
        if not (root/"full-data-v1/ready"/(scene+".json")).is_file():
            raise RuntimeError("Unverified assets: "+scene)
        while int(subprocess.check_output(["nvidia-smi","--id=1","--query-gpu=memory.free",
                   "--format=csv,noheader,nounits"],text=True).strip())<6500:
            time.sleep(30)
        with (area/(scene+".log")).open("ab") as logfile:
            result=subprocess.run([sys.executable,str(scripts/"run_unlinked.py"),scene,"--split","full"],
                                  stdout=logfile,stderr=subprocess.STDOUT)
        present={f.stem for f in (area/"full"/scene).glob("*.json")}
        print(scene,len(present),len(ids),result.returncode,flush=True)
        if result.returncode or ids!=present:
            raise RuntimeError("Incomplete scene: "+scene)


if __name__=="__main__":
    main()
