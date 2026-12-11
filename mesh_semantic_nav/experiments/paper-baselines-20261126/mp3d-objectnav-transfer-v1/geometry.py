"""Translate annotated MP3D triangles into the existing HSSD semantic/ray interfaces."""
import json, sys
from pathlib import Path
import cv2
import numpy as np
D=Path(__file__).resolve().parent
F=json.loads((D/'frozen/freeze.json').read_bytes())
def load_geometry(scene):
    mesh=Path(F['meshes'][scene]); ply=mesh.with_name(scene+'_semantic.ply')
    with ply.open('rb') as file:
        header=[]
        for _ in range(128):
            line=file.readline().decode('ascii').strip();header.append(line)
            if line=='end_header':break
        offset=file.tell()
    vi=next(i for i,s in enumerate(header) if s.startswith('element vertex '))
    fi=next(i for i,s in enumerate(header) if s.startswith('element face '))
    assert header[vi+1:fi]==['property float x','property float y','property float z','property uchar red','property uchar green','property uchar blue']
    assert header[fi+1:]==['property list uchar int vertex_indices','property int object_id','end_header']
    nv,nf=[int(header[i].split()[-1]) for i in [vi,fi]]
    vd=np.dtype([('v','<f4',3),('rgb','u1',3)]);fd=np.dtype([('n','u1'),('f','<i4',3),('id','<i4')])
    source=np.memmap(ply,vd,'r',offset,(nv,));fac=np.memmap(ply,fd,'r',offset+nv*vd.itemsize,(nf,))
    assert (fac['n']==3).all()
    v=np.ascontiguousarray(source['v']);f=np.ascontiguousarray(fac['f']); owners=np.ascontiguousarray(fac['id'])
    cats={};objs={}
    for line in mesh.with_suffix('.house').read_text().splitlines():
        t=line.split()
        if t and t[0]=='C':cats[int(t[1])]=int(t[4])
        if t and t[0]=='O':objs[int(t[1])]=(int(t[3]),np.asarray(t[4:7],float))
    order=np.argsort(owners,kind='stable'); ids,counts=np.unique(owners[order],return_counts=True)
    groups=dict(zip(ids,np.split(order,np.cumsum(counts)[:-1])))
    e0=[];e1=[]
    for obj,(_,center) in objs.items():
        if obj not in groups:continue
        pts=v[f[groups[obj]].ravel()]
        c=(pts.max(0)+pts.min(0))/2
        e0.append(np.linalg.norm(center-c));e1.append(np.linalg.norm(center-c[[0,2,1]]*[1,-1,1]))
        if len(e0)==40:break
    err=np.median([e0,e1],axis=1)
    if min(err)>.5 or min(err)>.5*max(err):raise ValueError((scene,err))
    if err.argmin()==0:v=np.ascontiguousarray(v[:,[0,2,1]]*np.array([1,1,-1],dtype='f4'))
    bycat={value:key for key,value in F['scene_category_ids'].items()}
    labels={i:bycat[cats[c]] for i,(c,_) in objs.items() if c in cats and cats[c] in bycat and i in groups}
    return v,f,owners,groups,labels,err
def build(scene):
    folder=D/'maps/known';folder.mkdir(parents=True,exist_ok=True)
    name=folder/(scene+'.json')
    if name.is_file():return
    v,f,owners,groups,labels,err=load_geometry(scene); res=.025
    entries=[];masks={};samples={}
    for i,cat in labels.items():
        tri=v[f[groups[i]]]; area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        cum=area.cumsum(dtype=float)
        if cum[-1]<=0:continue
        picked=tri[np.searchsorted(cum,(np.arange(48)+.5)*cum[-1]/48)]
        u=np.sqrt((np.arange(48)*.61803398875+.31)%1);w=(np.arange(48)*.41421356237+.67)%1
        samples[str(i)]=(picked[:,0]*(1-u[:,None])+picked[:,1]*(u*(1-w))[:,None]+picked[:,2]*(u*w)[:,None]).astype('f4')
        xy=np.rint(tri[:,:,[0,2]]/res).astype('i4');lo=xy.min((0,1));hi=xy.max((0,1))
        mask=np.zeros(tuple((hi-lo+1)[::-1]),np.uint8)
        for triangle in np.ascontiguousarray(xy-lo):cv2.fillConvexPoly(mask,triangle,1)
        masks[str(i)]=mask.astype(bool)
        entries.append(dict(node_id=i,category=cat,min_y=float(tri[:,:,1].min()),max_y=float(tri[:,:,1].max()),origin_xz=lo.tolist()))
    np.savez_compressed(folder/(scene+'.npz'),**masks);np.savez_compressed(folder/(scene+'.samples.npz'),**samples)
    temp=name.with_suffix('.tmp');temp.write_text(json.dumps(dict(scene=scene,resolution=res,entities=entries,axis_median_errors=err.tolist())));temp.replace(name)
    print(scene,len(entries),'instances',*err,flush=True)
def rays(scene):
    from mesh_views import SceneRays,EmbreeScene,TriangleMesh
    obj=SceneRays.__new__(SceneRays);v,f,obj.owners,*_=load_geometry(scene)
    obj.scene=EmbreeScene();obj.geometry=TriangleMesh(obj.scene,v,f)
    with np.load(D/'maps/known'/(scene+'.samples.npz')) as data:obj.samples={int(k):data[k] for k in data}
    return obj
if __name__=='__main__':
    for s in list(F['pilot'])+[s for s in F['full'] if s not in F['pilot']]:build(s)

