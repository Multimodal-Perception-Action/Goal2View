import time
from pathlib import Path
from report import report

root=Path(__file__).resolve().parent
for phase in ('pilot','full'):
    while not all((root/lane/(phase+'-passed.json')).exists() for lane in ('fast','view')):
        for lane in ('fast','view'):
            if 'Traceback' in (root/(lane+'.log')).read_text(errors='replace'):
                raise RuntimeError(lane+' failed before '+phase)
        time.sleep(10)
    report(phase)
