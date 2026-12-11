from pathlib import Path
import numpy as np,json,sys
from collections import Counter,defaultdict
from scipy.spatial import cKDTree
from geometry import D,F,load_geometry
def inspect(s):
    v,f,own,groups,labels,err=load_geometry(s)
    # Trees contain all annotated triangle centroids rather than just the evaluation classes.
    tri=v[f];ctr=tri.mean(1);tree=cKDTree(ctr)
    tree_raw=cKDTree(ctr[:,[0,2,1]]*np.array([1,-1,1]))
    t1=cKDTree(ctr*np.array([-1,1,-1])); samples=[];devices=[]
    for file in sorted((D/'frames'/s).glob('*.npz')):
        with np.load(file) as fr:
            rgb,z,ids,K,pose=fr['rgb'],fr['depth'],fr['instance'],fr['K'],fr['camera_to_world']
        y,x=np.nonzero((z>0)&(ids>=0));y=y[::45];x=x[::45];zp=z[y,x]
        xyz=np.column_stack(((x-K[0,2])*zp/K[0,0],(y-K[1,2])*zp/K[1,1],zp))@pose[:3,:3].T+pose[:3,3]
        samples.extend(xyz);devices.extend(ids[y,x])
    xyz=np.array(samples);given=np.array(devices);dist,idx=tree.query(xyz)
    print(s,'bounds',v.min(0),v.max(0),'obs',xyz.min(0),xyz.max(0),'median dist',np.median(dist),'close',np.mean(dist<.075),flush=True)
    mask=dist<.075
    print('offsets',Counter((given[mask]-own[idx[mask]]).tolist()).most_common(12),flush=True)
    print('median raw',np.median(tree_raw.query(xyz)[0]),'flipped',np.median(t1.query(xyz)[0]),flush=True)
    for i in list(set(given[mask]))[:10]:print('sensor',i,'owners',Counter(own[idx[(given==i)&mask]].tolist()).most_common(4))
if __name__=='__main__':
    for s in ['2azQ1b91cZZ','QUCTc6BB5sX']:inspect(s)

