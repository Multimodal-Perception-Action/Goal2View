"""Process verified Clio scenes from the other end of the manifest under the same scene lock."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from scene_scope import scoped_assets


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--offset",type=int,default=0)
    args=p.parse_args()
    root=Path(os.environ["E"])
    clio=root/"clio-batch"
    queue=clio/"hssd-full-queue-v1"
    scenes=sorted({json.loads(row)["scene"] for row in (root/"frozen/policy-inputs.jsonl").read_text().splitlines()},reverse=True)
    scenes=scenes[args.offset:]+scenes[:args.offset]
    for scene in scenes:
        if (clio/"hssd-graph-v1"/scene/"result.json").exists():
            continue
        while int(subprocess.check_output(["nvidia-smi","--id=1","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())<9000:
            time.sleep(30)
        with (queue/(f"extra-{args.offset}-"+scene+".log")).open("ab") as log:
            run=subprocess.run(["bash",str(clio/"run_full_scene.sh"),scene,str(scoped_assets(scene))],stdout=log,stderr=subprocess.STDOUT)
        print(scene,run.returncode,flush=True)


if __name__=="__main__":
    main()
