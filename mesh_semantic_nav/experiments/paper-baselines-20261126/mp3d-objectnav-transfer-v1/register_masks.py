"""Project official MP3D triangle instance IDs into each frozen RGB-D camera."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from geometry import D,F,load_geometry
A=D/'aligned-v2'
def register(scene):
    src=D/'frames'/scene;out=A/'frames'/scene;out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():return
    v,faces,owners,*_=load_geometry(scene)
    tree=EmbreeScene();geom=TriangleMesh(tree,v,faces)
    meta=json.loads((src/'manifest.json').read_bytes());frames=[];total=valid=0
    for entry in meta['frames']:
        file=src/entry['file'];assert hashlib.sha256(file.read_bytes()).hexdigest()==entry['sha256']
        with np.load(file) as f: fr=dict(f)
        depth,K,pose=fr['depth'],fr['K'],fr['camera_to_world']
        y,x=np.nonzero(depth>0)
        local=np.column_stack(((x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones(len(y))))
        direction=np.ascontiguousarray(local@pose[:3,:3].T,dtype='f4')
        origin=np.ascontiguousarray(np.broadcast_to(pose[:3,3],direction.shape),dtype='f4')
        hit=tree.run(origin,direction,output=1);idx=hit['primID']
        mask=(idx>=0)&(np.abs(hit['tfar']-depth[y,x])<=.075)
        ids=np.full(depth.shape,-1,'i4');ids[y[mask],x[mask]]=owners[idx[mask]]
        total+=len(y);valid+=int(mask.sum());fr['instance']=ids
        dest=out/entry['file'];np.savez_compressed(dest,**fr)
        frames.append(dict(file=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),original_sha256=entry['sha256'],
                           valid_depth=len(y),depth_consistent=int(mask.sum()),annotated_pixels=int((ids>=0).sum())))
    if valid==0:raise ValueError(f'{scene} has no depth-verified instance pixels')
    meta.update(frames=frames,semantic_source='first hit on the annotated MP3D mesh; mask where depth differs by more than 0.075 m',
                depth_consistency=valid/total)
    tmp=out/'manifest.tmp';tmp.write_text(json.dumps(meta,indent=2));tmp.replace(out/'manifest.json')
    print(scene,valid,total,round(valid/total,4),flush=True)
if __name__=='__main__':
    for s in list(F['pilot'])+[s for s in F['full'] if s not in F['pilot']]:register(s)

