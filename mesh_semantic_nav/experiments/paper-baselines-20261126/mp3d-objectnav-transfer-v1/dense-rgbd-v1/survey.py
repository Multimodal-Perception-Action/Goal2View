"""Geometry-only camera placement, complete navigable-island sweep and independent RGB-D coverage audit."""
import sys,hashlib,json,shutil
from pathlib import Path
import numpy as np,habitat_sim as hs
from habitat_sim.utils.common import quat_from_angle_axis
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from layout import *
sys.path.insert(0,str(PREVIOUS))
from geometry import load_geometry
K=np.array([[80.,0.,79.5],[0.,80.,59.5],[0.,0.,1.]])
yy,xx=np.indices((120,160))
directions=np.stack(((xx-79.5)/80.,(yy-59.5)/80.,np.ones_like(xx)),axis=-1)
def support(pf):
    verts=np.asarray(pf.build_navmesh_vertices());indices=np.asarray(pf.build_navmesh_vertex_indices(),int).reshape(-1,3)
    pts=[]
    for tri in verts[indices]:
        a,b,c=tri
        length=max(np.linalg.norm(a-b),np.linalg.norm(a-c),np.linalg.norm(b-c))
        n=max(1,int(np.ceil(length/.38)))
        r,t=np.triu_indices(n);u=(r+1/3)/n;w=(t-r+1/3)/n
        pts.append(a+u[:,None]*(b-a)+w[:,None]*(c-a))
    points=np.vstack(pts)
    # Preserve separate navigation islands even with vertically/horizontally adjacent sampling bins.
    islands=np.fromiter((pf.get_island(p) for p in points),int,count=len(points))
    valid=islands>=0;points=points[valid];islands=islands[valid]
    _,idx=np.unique(np.c_[islands,np.floor(points/.35).astype(int)],axis=0,return_index=True)
    return points[idx],islands[idx]
def cover(pf,tree,old):
    refs,islands=support(pf);eye=np.array([0.,1.1,0.]);points=np.vstack([old,refs]);index=cKDTree(refs)
    covered=np.zeros(len(refs),bool);choices=[];vis=[]
    for i,p in enumerate(points):
        ids=np.asarray(index.query_ball_point(p,2.25),int)
        ids=ids[(islands[ids]==pf.get_island(p))&(abs(refs[ids,1]-p[1])<=.45)]
        if len(ids):
            d=np.ascontiguousarray(refs[ids]-p,'f4');nz=np.linalg.norm(d,axis=1)>.02
            keep=np.ones(len(ids),bool)
            if nz.any():
                o=np.ascontiguousarray(np.broadcast_to(p+eye,(nz.sum(),3)),'f4');hit=tree.run(o,d[nz],output=1)
                keep[nz]=(hit['primID']<0)|(hit['tfar']>=.99)
            ids=ids[keep]
        vis.append(ids)
        if i<len(old):covered[ids]=True;choices.append(i)
    while not np.all(covered):
        gain=[np.count_nonzero(~covered[ids]) for ids in vis]
        best=int(np.argmax(gain))
        if gain[best]==0:raise RuntimeError('Uncovered navigation sample')
        choices.append(best);covered[vis[best]]=True
    stats={str(int(k)):{'reference_cells':int(sum(islands==k)),
                         'stations':int(sum(pf.get_island(points[i])==k for i in choices))} for k in np.unique(islands)}
    return points[choices],dict(reference_cells=len(refs),covered=int(covered.sum()),islands=stats)
def rotations(yaw,pitch):
    return quat_from_angle_axis(yaw,np.array([0.,1.,0.]))*quat_from_angle_axis(pitch,np.array([1.,0.,0.]))
def capture(sim,agent,pos,yaw,pitch):
    st=hs.AgentState();st.position=pos;st.rotation=rotations(yaw,pitch);agent.set_state(st)
    obs=sim.get_sensor_observations();state=agent.get_state().sensor_states['rgb'];q=state.rotation
    pose=np.eye(4);pose[:3,:3]=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()@np.diag([1.,-1.,-1.]);pose[:3,3]=state.position
    depth=obs['depth'].copy();depth[(depth<.15)|(depth>5)|~np.isfinite(depth)]=0.
    return dict(rgb=obs['rgb'][:,:,:3],depth=depth,K=K,camera_to_world=pose)
def register(frame,tree,owners):
    pose=frame['camera_to_world'];depth=frame['depth'];v=depth>0
    dirs=np.ascontiguousarray(directions[v]@pose[:3,:3].T,'f4');src=np.ascontiguousarray(np.broadcast_to(pose[:3,3],dirs.shape),'f4')
    hit=tree.run(src,dirs,output=1);ok=(hit['primID']>=0)&(abs(hit['tfar']-depth[v])<=.075)
    ids=np.full(depth.shape,-1,'i4');y,x=np.nonzero(v);ids[y[ok],x[ok]]=owners[hit['primID'][ok]]
    frame['instance']=ids
def voxels(frame):
    pose=frame['camera_to_world'];z=frame['depth'][::4,::4];ok=z>0
    points=(directions[::4,::4][ok]*z[ok,None])@pose[:3,:3].T+pose[:3,3]
    return set(map(tuple,np.unique(np.floor(points/.20).astype('i4'),axis=0)))
def independent(sim,agent,pf,voxelset,seed,levels):
    pf.seed(seed);rng=np.random.default_rng(seed)
    kd=cKDTree(np.asarray(list(voxelset))*.20);num=den=0;by={}
    # Uniform area probes, plus level-stratified probes, independent of selected cameras.
    points=np.array([pf.get_random_navigable_point() for _ in range(4096)])
    assigned=np.abs(points[:,1,None]-levels).argmin(1)
    for level in np.unique(assigned):
        pool=points[assigned==level];pts=pool[:48]
        test=set()
        for p in pts:
            f=capture(sim,agent,p,rng.uniform(-np.pi,np.pi),np.deg2rad(rng.uniform(-30,30)))
            test.update(voxels(f))
        d=kd.query(np.asarray(list(test))*.20)[0];hit=int(np.count_nonzero(d<=.25));num+=hit;den+=len(d)
        by[str(level)]=dict(probe_views=len(pts),surface_cells=len(d),hits=hit)
    return dict(seed=seed,hits=num,tested=den,recall=num/den,by_level=by)
def build(s):
    root=WORK/'frames'/s;root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').is_file():return
    mesh=Path(F['meshes'][s]);cfg=hs.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.enable_physics=False;cfg.gpu_device_id=1
    ag=hs.agent.AgentConfiguration();specs=[]
    for name,typ in [('rgb',hs.SensorType.COLOR),('depth',hs.SensorType.DEPTH)]:
        t=hs.CameraSensorSpec();t.uuid=name;t.sensor_type=typ;t.resolution=[120,160];t.hfov=90;t.position=[0,1.1,0];specs.append(t)
    ag.sensor_specifications=specs
    v,f,owner,groups,labels,_=load_geometry(s);tree=EmbreeScene();geom=TriangleMesh(tree,v,f)
    sparse=PREVIOUS/'aligned-v2/frames'/s;prior=json.loads((sparse/'manifest.json').read_bytes())
    lrows=[line.split() for line in mesh.with_suffix('.house').read_text().splitlines() if line.startswith('L ')]
    levels=np.asarray([float(t[9]) for t in lrows]) # floor of each official level bounding box (Z-up).
    frames=[];surface=set();objects=set();sparseobjs=set();categories=set();tallies={}
    def append(fr,name):
        dest=root/name
        if not dest.exists():np.savez_compressed(dest,**fr)
        ids,counts=np.unique(fr['instance'][fr['instance']>=0],return_counts=True)
        objects.update(map(int,ids[counts>=64]));surface.update(voxels(fr))
        frames.append(dict(file=name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    with hs.Simulator(hs.Configuration(cfg,[ag])) as sim:
        pf=sim.pathfinder;assert pf.load_nav_mesh(str(mesh.with_suffix('.navmesh')));agent=sim.get_agent(0)
        old=np.array(prior['positions']);stations,cov=cover(pf,tree,old)
        for r in prior['frames']:
            fn=r['file'];source=sparse/fn;assert hashlib.sha256(source.read_bytes()).hexdigest()==r['sha256']
            shutil.copyfile(source,root/fn)
            with np.load(source) as z:append(dict(z),fn)
        sparseobjs=set(objects);sparse_surface=set(surface)
        for i,p in enumerate(stations):
            for j in range(4):
                for k,deg in enumerate([-23,23]):
                    fn=f's{i:04}-{j}-{k}.npz'
                    if (root/fn).exists():
                        with np.load(root/fn) as z:fr=dict(z)
                    else:
                        fr=capture(sim,agent,p,j*np.pi/2,np.deg2rad(deg));register(fr,tree,owner)
                    append(fr,fn)
        old_check=independent(sim,agent,pf,sparse_surface,73129,levels)
        new_check=independent(sim,agent,pf,surface,73129,levels)
    truth=set(labels)
    def seen(obs):
        return dict(instances=len(truth&obs),total_instances=len(truth),categories=sorted({labels[i] for i in truth&obs}),total_categories=sorted(set(labels.values())))
    summary=dict(scene=s,stations=len(stations),level_z=levels.tolist(),levels=len(levels),frames=len(frames),navmesh=cov,
                 sparse=seen(sparseobjs),dense=seen(objects),sparse_surface=old_check,dense_surface=new_check,
                 observed_surface_voxels=len(surface),sparse_surface_voxels=len(sparse_surface))
    assert set(new_check['by_level'])==set(old_check['by_level']) and new_check['hits']>=old_check['hits']
    summary['station_positions']=stations.tolist()
    (root/'coverage.json').write_text(json.dumps(summary))
    tmp=root/'manifest.tmp';tmp.write_text(json.dumps(dict(scene=s,frames=frames,positions=stations.tolist(),coverage='coverage.json')));tmp.replace(root/'manifest.json')
    print(s,len(stations),len(frames),new_check['recall'],seen(objects)['instances'],len(truth),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:] or SCENES:build(s)

