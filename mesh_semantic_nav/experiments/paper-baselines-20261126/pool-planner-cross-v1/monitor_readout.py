"""Monitor two detached experiment drivers and publish paired tables when a lane passes."""
import os
import sys
import time
from pathlib import Path

from common import ROOT
from paired_metrics import report


def main(pids):
    last = {}
    done = set()
    while len(done) != len(pids):
        for lane, pid in pids.items():
            if lane in done:
                continue
            folder = ROOT / lane
            if (folder / "full-passed.json").is_file():
                report(lane, "full")
                done.add(lane)
                print(f"{lane} full validated, paired tables ready", flush=True)
                continue
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                raise SystemExit(f"{lane} supervisor {pid} exited without full validation")
            counts = tuple(sum(1 for _ in (folder / "episodes" / ds).glob("*/*.json.gz"))
                           for ds in ("hssd", "mp3d"))
            if counts != last.get(lane):
                print(time.strftime("%H:%M:%S"), lane, *counts, flush=True)
                last[lane] = counts
        if len(done) < len(pids):
            time.sleep(45)


if __name__ == "__main__":
    main(dict(pools=int(sys.argv[1]), route=int(sys.argv[2])))

