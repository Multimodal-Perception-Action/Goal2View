"""Finish auditing both full runs and write data products on 106 after disconnection."""
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
for lane in ('highest','fixed'):
    while not (HERE/lane/'full-summary.json').exists():
        if (HERE/lane/'full-passed.json').exists() and (HERE/('readout-'+lane+'.log')).exists():
            lines=(HERE/('readout-'+lane+'.log')).read_text(errors='replace')
            if 'Traceback' in lines:
                raise RuntimeError(lane+' readout failed')
        if 'Traceback' in (HERE/(lane+'-supervisor.log')).read_text(errors='replace'):
            raise RuntimeError(lane+' supervisor failed')
        time.sleep(10)
    subprocess.run([sys.executable,str(HERE/'paired_scenes.py'),lane],check=True)
subprocess.run([sys.executable,str(HERE/'make_report.py')],check=True)
print('audits and report complete',flush=True)
