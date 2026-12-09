"""Validate RGB-D/instance registration against scene annotations without consulting eval goals."""
from pathlib import Path
import json,sys,numpy as np
from scipy.ndimage import binary_dilation
D=Path(__file__).resolve().parent;F=json.loads((D/'frozen/freeze.json').read_bytes())
A=D/'aligned-v2' if '--aligned' in sys.argv else D
rows=[]
for s in F['full']:
    source=D/'maps/known';meta=json.loads((source/(s+'.json')).read_bytes())
    items={e['node_id']:e for e in meta['entities']};res=meta['resolution']
    with np.load(source/(s+'.npz')) as z:masks={i:binary_dilation(np.pad(z[str(i)],3),iterations=3) for i in items}
    counts={};matched=total=0;root=A/'frames'/s
    for info in json.loads((root/'manifest.json').read_bytes())['frames']:
        with np.load(root/info['file']) as f:
            depth=f['depth'];ids=f['instance'];K=f['K'];pose=f['camera_to_world']
        for i in np.unique(ids):
            if i not in items:continue
            yy,xx=np.nonzero((ids==i)&(depth>0))
            if len(yy)<64:continue
            e=items[i];counts[e['category']]=counts.get(e['category'],0)+len(yy)
            yy=yy[::8];xx=xx[::8];z=depth[yy,xx]
            points=np.column_stack(((xx-K[0,2])*z/K[0,0],(yy-K[1,2])*z/K[1,1],z))@pose[:3,:3].T+pose[:3,3]
            uv=np.rint(points[:,[0,2]]/res).astype(int)-e['origin_xz']+3
            mask=masks[i];within=(uv[:,0]>=0)&(uv[:,0]<mask.shape[1])&(uv[:,1]>=0)&(uv[:,1]<mask.shape[0])
            within &= (points[:,1]>=e['min_y']-.1)&(points[:,1]<=e['max_y']+.1)
            matched+=int(mask[uv[within,1],uv[within,0]].sum());total+=len(points)
    rows.append(dict(scene=s,registered_samples=total,near_assigned_geometry=matched,fraction=matched/total if total else None,observed_category_pixels=counts,known_categories=sorted(set(e['category'] for e in items.values()))))
    print(s,round(matched/max(total,1),3),len(counts),flush=True)
(A/'results').mkdir(exist_ok=True)
(A/'results/view-registration.json').write_text(json.dumps(rows,indent=2))

