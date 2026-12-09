"""Apply the frozen visual adapters to the scene-wide camera manifest; never open the episode goals."""
import json,hashlib,os,sys,time
from pathlib import Path
import numpy as np
from layout import *
EXT=PAPERS/'external-four-v1'
sys.path.insert(0,str(EXT))
import common
common.HERE=WORK;common.FRAMES=WORK/'frames';common.CATEGORIES=F['categories'];common.frames=frames
def vl(scene):
    import vlmaps_maps as v
    import torch
    torch.set_num_threads(2)
    v.BACKGROUND=[b for b in v.BACKGROUND if b not in common.CATEGORIES]
    mapper=v.VLMapBuilder.__new__(v.VLMapBuilder);net,*bundle=mapper._init_lseg()
    model,_=v.clip.load('ViT-B/32',device='cuda');model.eval()
    words=[x.replace('_',' ') for x in common.CATEGORIES]+v.BACKGROUND
    qmat=v.get_lseg_score(model,words,np.eye(mapper.clip_feat_dim,dtype=np.float32),mapper.clip_feat_dim,use_multiple_templates=True,add_other=True)
    def save(method,s,group,res,meta):
        meta['frames']=len(json.loads((WORK/'frames'/s/'manifest.json').read_bytes())['frames'])
        return common.save_footprints(method,s,group,res,meta)
    v.save_footprints=save
    with torch.inference_mode():v.build(scene,net,bundle,qmat)
def features(s,ob):
    import torch
    cache=WORK/'features';cache.mkdir(exist_ok=True)
    path=cache/(s+'.npz')
    if not path.exists():
        model,transform,text=ob.encoder();crops=[];emb=[];identities=[];frameids=[];pts=[]
        def flush():
            if crops:
                with torch.inference_mode():
                    emb.extend(ob.F.normalize(model.encode_image(torch.stack(crops).to('cuda')).float(),dim=-1).cpu().numpy())
                crops.clear()
        for idx,fr in enumerate(frames(s)):
            ids,counts=np.unique(fr['instance'][fr['depth']>0],return_counts=True)
            for obj in ids[(ids>=0)&(counts>=64)]:
                mask=(fr['instance']==obj)&(fr['depth']>.1)&(fr['depth']<=6.)
                y,x=np.nonzero(mask)
                if len(y)<64:continue
                xyz,_=common.backproject(fr,y,x);xyz=np.asarray(ob.cloud(xyz).voxel_down_sample(.025).points).astype('f4')
                if len(xyz)<16:continue
                crop=np.where(mask[:,:,None],fr['rgb'],np.uint8(127))[max(0,y.min()-2):y.max()+3,max(0,x.min()-2):x.max()+3]
                crops.append(transform(ob.Image.fromarray(crop)));identities.append(int(obj));frameids.append(idx);pts.append(xyz)
                if len(crops)==8:flush()
            if idx%100==0:print('encoded',s,idx,len(identities),flush=True)
        flush()
        tmp=path.with_suffix('.tmp.npz');np.savez(tmp,feature=np.asarray(emb).reshape(-1,1024),ids=identities,frame=frameids,xyz=np.vstack(pts) if pts else np.empty((0,3)),offsets=np.cumsum([0]+[len(a) for a in pts]),text=text);tmp.replace(path)
    with np.load(path,allow_pickle=False) as z:return dict(z)
def objects(s):
    import objects as ob,torch
    torch.set_num_threads(2)
    ob.CG=next((EXT/'vendor').glob('concept-graphs-*/conceptgraph'))
    ob.OV=next((EXT/'vendor').glob('OVSG-*/ovsg/env/algo/notion.py'))
    obs=features(s,ob)
    def save(method,scene,groups,res,meta):
        if method=='ovsg':
            paths=WORK/'shared-targets';paths.mkdir(exist_ok=True)
            np.savez_compressed(paths/(scene+'.npz'),**{str(i):a.astype('f4') for i,(_,a,_) in enumerate(groups)})
        common.save_footprints(method,scene,groups,res,meta)
    ob.save_footprints=save
    for name in ['ovsg','conceptgraphs']:
        if not (WORK/'maps'/name/(s+'.json')).is_file():getattr(ob,name)(s,obs)
if __name__=='__main__':
    method,scene=sys.argv[1:]
    if method=='vlmaps':vl(scene)
    else:objects(scene)

