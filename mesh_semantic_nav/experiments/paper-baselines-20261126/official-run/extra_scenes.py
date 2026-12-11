"""Back-to-front scene scheduling in the existing native, locked full evaluator."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from scene_scope import scoped_assets


def main():
    p=argparse.ArgumentParser()
    p.add_argument("shard",type=int,choices=[0,1])
    args=p.parse_args()
    root=Path(os.environ["E"])
    runs=root/"official-run/paired-v1/full"
    scenes=sorted({json.loads(x)["scene"] for x in (root/"frozen/policy-inputs.jsonl").read_text().splitlines()},reverse=True)
    for scene in scenes[args.shard::2]:
        if (runs/(scene+"-official.log")).exists():
            continue
        while int(subprocess.check_output(["nvidia-smi","--id=1","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())<20500:
            time.sleep(45)
        subprocess.run([sys.executable,str(root/"official-run/run_full.py"),"--scenes",scene,
                        "--assets",str(scoped_assets(scene)),"--maps",str(root/"dual_map/full_semantic_maps_v1")],check=True)


if __name__=="__main__":
    main()
