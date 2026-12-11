"""Rebuild only the three adapters consuming instance masks in a fresh cache."""
import argparse,concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent;A=D/'aligned-v2';E=D.parent
F=json.loads((D/'frozen/freeze.json').read_bytes())
H=Path('/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110')
SCENES=list(F['pilot'])+[s for s in F['full'] if s not in F['pilot']]
def wait(s):
    for _ in range(600):
        if (A/'frames'/s/'manifest.json').is_file():return
        time.sleep(2)
    raise RuntimeError('Registered frames missing: '+s)
def clio(s):
    wait(s)
    with (D/'logs'/('clio-aligned-'+s+'.log')).open('a') as log:
        subprocess.run([str(H/'env/bin/python'),'-u',str(D/'clio-batch/hssd_clio.py'),str(A/'frames'),str(H/'checkpoints/laion2b_s32b_b79k.bin'),str(A/'clio-out'),s],stdout=log,stderr=subprocess.STDOUT,check=True)
def objects():
    sys.path.insert(0,str(E/'external-four-v1'));import common
    common.HERE=A;common.FRAMES=A/'frames';common.CATEGORIES=F['categories']
    import objects as ob
    ob.CG=next((E/'external-four-v1/vendor').glob('concept-graphs-*/conceptgraph'))
    ob.OV=next((E/'external-four-v1/vendor').glob('OVSG-*/ovsg/env/algo/notion.py'))
    for s in SCENES:
        wait(s)
        for name in ['conceptgraphs','ovsg']:
            if not (A/'maps'/name/(s+'.json')).is_file():getattr(ob,name)(s,ob.observations(s))
if __name__=='__main__':
    if sys.argv[1]=='objects':objects()
    else:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(clio,SCENES))

