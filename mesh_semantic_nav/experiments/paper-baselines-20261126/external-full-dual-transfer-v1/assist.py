"""Process unstarted 224-pixel buildings from the back while the forward queue continues."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import campaign
root=Path(__file__).resolve().parent
spec=json.loads((root/'protocol.json').read_bytes())
work=[s for s in reversed(list(spec['tasks']['hssd']['full'])) if not (root/'logs/full/view/hssd'/(s+'.log')).exists()]
with ThreadPoolExecutor(9) as pool:
    jobs=[pool.submit(campaign.run_one,'full','hssd',s,'view') for s in work]
    for j in jobs:j.result()
