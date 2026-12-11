"""Produce the readouts as soon as both gated phases finish, even after SSH exits."""
import os
import sys
import time
from pathlib import Path
from readout import analyze

HERE = Path(__file__).resolve().parent
lane, pid = sys.argv[1], int(sys.argv[2])
for phase in ('pilot','full'):
    while not (HERE/lane/(phase+'-passed.json')).exists():
        if not Path('/proc',str(pid),'cmdline').exists():
            raise RuntimeError('Supervisor exited before '+phase)
        time.sleep(8)
    analyze(lane,phase)
