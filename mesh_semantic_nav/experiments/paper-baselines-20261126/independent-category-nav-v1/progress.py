import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for method in ('partnr','mt_eqa','ok_robot','habitat_snap'):
    counts=[]
    for d in ('hssd','mp3d'):
        scenes=ROOT/'episodes'/method/d
        counts.append(sum(sum(x.name.endswith('.gz') for x in os.scandir(s.path)) for s in os.scandir(scenes)))
    print(method,*counts,flush=True)
print('gates:', ' '.join(sorted(x.name for x in os.scandir(ROOT/'gates'))),flush=True)
