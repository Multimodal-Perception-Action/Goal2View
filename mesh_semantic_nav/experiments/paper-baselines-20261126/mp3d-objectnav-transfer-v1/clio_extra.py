"""Work from the other end of the frozen scene list with the pinned CPU encoder."""
from pathlib import Path
import concurrent.futures,json,os,subprocess
D=Path(__file__).resolve().parent
F=json.loads((D/'frozen/freeze.json').read_bytes())
def one(s):
    with (D/'logs'/('clio-map-'+s+'.log')).open('a') as log:
        p='/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONPATH=str(D.parent/'clio-batch/site'))
        subprocess.run([p+'/env/bin/python','-u',str(D/'clio-batch/hssd_clio.py'),str(D/'frames'),p+'/checkpoints/laion2b_s32b_b79k.bin',str(D/'clio-out'),s],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    list(pool.map(one,[s for s in reversed(sorted(F['full'])) if s not in F['pilot']]))

