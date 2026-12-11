"""Run complete validation scenes after a successful two-method pilot, with restart support."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from summarize import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--scenes", nargs="+")
    p.add_argument("--gpu", type=int, default=1)
    args = p.parse_args()
    base = Path(__file__).resolve().parent
    exp = base.parent
    if not summarize(exp, "pilot", False):
        raise SystemExit("Paired pilot still incomplete")
    all_scenes = sorted({json.loads(row)["scene"]
                         for row in (exp / "frozen/policy-inputs.jsonl").read_text().splitlines()})
    scenes = args.scenes or all_scenes
    if not set(scenes) <= set(all_scenes):
        raise ValueError("Scene outside frozen validation split")
    directory = base / "paired-v1/full"
    directory.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        with (directory / (scene+".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Scene is already being evaluated:", scene, flush=True)
                continue
            for method in ["official", "dual"]:
                command = [sys.executable, str(base / "paired_eval.py"), "--split", "full",
                           "--scene", scene, "--method", method, "--assets", str(args.assets),
                           "--maps", str(args.maps), "--gpu", str(args.gpu)]
                if not (args.maps / (scene+".npz")).exists() or not (
                    args.assets / "scenes" / (scene+".scene_instance.json")).exists():
                    raise FileNotFoundError("Scene inputs incomplete for "+scene)
                log = directory / (scene+"-"+method+".log")
                with log.open("ab") as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    print("FAILED", scene, method, result.returncode, str(log), flush=True)
                    break
                print("Finished", scene, method, flush=True)
    summarize(exp, "full", True)


if __name__ == "__main__":
    main()
