import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent
PAPERS=PREVIOUS.parent
# Local SSD avoids repeatedly reading large visual features from the shared filesystem.
WORK=Path('/amax/lijingxuan/glmap-runtime/mp3d-objectnav-dense-rgbd-v1')
F=json.loads((PREVIOUS/'frozen/freeze.json').read_bytes())
SCENES=list(F['pilot'])+[s for s in F['full'] if s not in F['pilot']]
def frames(scene):
    import numpy as np,hashlib
    folder=WORK/'frames'/scene
    meta=json.loads((folder/'manifest.json').read_bytes())
    for r in meta['frames']:
        p=folder/r['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        with np.load(p,allow_pickle=False) as f:yield dict(f)

