"""Run the previously pinned method components on the new scene observations."""
import sys,json,os,time
from pathlib import Path
D=Path(__file__).resolve().parent;E=D.parent
F=json.loads((D/'frozen/freeze.json').read_bytes())
method=sys.argv[1]
sys.path.insert(0,str(E/'external-four-v1'))
import common
common.HERE=D;common.CATEGORIES=F['categories'];common.FRAMES=D/'frames'
scenes=list(F['pilot'])+[s for s in F['full'] if s not in F['pilot']]
for s in scenes:
    for _ in range(1800):
        if (D/'frames'/s/'manifest.json').is_file():break
        time.sleep(2)
    else:raise RuntimeError('Frames missing: '+s)
    if method=='clio':
        if (D/'clio-out'/s/'result.json').is_file():continue
        import subprocess
        subprocess.run([sys.executable,'-u',str(D/'clio-batch/hssd_clio.py'),str(D/'frames'),'/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/checkpoints/laion2b_s32b_b79k.bin', str(D/'clio-out'),s],check=True)
    elif method=='vlmaps':
        if (D/'maps/vlmaps'/(s+'.json')).is_file():continue
        import vlmaps_maps as v
        import torch,numpy as np
        if 'qmat' not in globals():
            torch.set_num_threads(2)
            v.BACKGROUND=[b for b in v.BACKGROUND if b not in common.CATEGORIES]
            mapper=v.VLMapBuilder.__new__(v.VLMapBuilder);net,*bundle=mapper._init_lseg()
            model,_=v.clip.load('ViT-B/32',device='cuda');model.eval()
            words=[x.replace('_',' ') for x in common.CATEGORIES]+v.BACKGROUND
            qmat=v.get_lseg_score(model,words,np.eye(mapper.clip_feat_dim,dtype='f4'),mapper.clip_feat_dim,use_multiple_templates=True,add_other=True)
        with torch.inference_mode():v.build(s,net,bundle,qmat)
    elif method=='objects':
        import objects
        objects.CG=next((E/'external-four-v1/vendor').glob('concept-graphs-*/conceptgraph'))
        objects.OV=next((E/'external-four-v1/vendor').glob('OVSG-*/ovsg/env/algo/notion.py'))
        for name in ['conceptgraphs','ovsg']:
            if not (D/'maps'/name/(s+'.json')).is_file():getattr(objects,name)(s,objects.observations(s))
    else:raise ValueError(method)

