"""Recover occlusion geometry exclusively from the same dense RGB-D supplied to OVSG."""
import json,time,sys,hashlib
import numpy as np,open3d as o3d
from scipy.spatial import cKDTree
from layout import *
def build(scene):
    root=WORK/'ray-mesh';root.mkdir(exist_ok=True);dest=root/(scene+'.npz')
    if dest.exists():return
    src=WORK/'maps/ovsg';meta=json.loads((src/(scene+'.json')).read_bytes())
    target_ids={}
    # Identical predicted regions and retrieval IDs for both navigation algorithms.
    with np.load(WORK/'shared-targets'/(scene+'.npz')) as target:
        samples={}
        for e in meta['entities']:
            oid=int(e['node_id']);canonical=int(e['retrieved_instance']);target_ids[oid]=canonical
            if canonical not in samples:samples[canonical]=np.asarray(target[str(oid)])
    vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=.04,sdf_trunc=.12,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor)
    cnt=0
    for f in frames(scene):
        rgb,depth=o3d.geometry.Image(np.ascontiguousarray(f['rgb'])),o3d.geometry.Image(np.ascontiguousarray(f['depth'],'f4'))
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(rgb,depth,depth_scale=1.,depth_trunc=5.001,convert_rgb_to_intensity=False)
        k=f['K'];intr=o3d.camera.PinholeCameraIntrinsic(f['depth'].shape[1],f['depth'].shape[0],k[0,0],k[1,1],k[0,2],k[1,2])
        vol.integrate(rgbd,intr,np.linalg.inv(f['camera_to_world']));cnt+=1
    mesh=vol.extract_triangle_mesh();verts=np.asarray(mesh.vertices).astype('f4');faces=np.asarray(mesh.triangles).astype('i4')
    if not len(faces):raise ValueError('Empty RGB-D reconstruction')
    owners=np.full(len(faces),-1,'i4');cloud_pts=[];cloud_ids=[]
    for obj,pts in sorted(samples.items()):
        cloud_pts.append(pts);cloud_ids.append(np.full(len(pts),obj,'i4'))
    if cloud_pts:
        tree=cKDTree(np.vstack(cloud_pts));cloud_ids=np.concatenate(cloud_ids)
        for first in range(0,len(faces),50000):
            part=faces[first:first+50000];dist,j=tree.query(verts[part].mean(1),distance_upper_bound=.075)
            good=np.isfinite(dist);owners[first+np.flatnonzero(good)]=cloud_ids[j[good]]
    samples48={}
    for canonical in samples:
        tri=verts[faces[owners==canonical]]
        if not len(tri):continue
        cum=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).cumsum(dtype=float)
        if cum[-1]<=0:continue
        p=tri[np.searchsorted(cum,(np.arange(48)+.5)*cum[-1]/48)]
        u=np.sqrt((np.arange(48)*.61803398875+.31)%1);w=(np.arange(48)*.41421356237+.67)%1
        samples48[str(canonical)]=(p[:,0]*(1-u[:,None])+p[:,1]*(u*(1-w))[:,None]+p[:,2]*(u*w)[:,None]).astype('f4')
    np.savez(root/(scene+'.samples.npz'),**samples48)
    (root/(scene+'.json')).write_text(json.dumps(dict(ids=target_ids,views=cnt,vertices=len(verts),triangles=len(faces),
        map_source_sha256=hashlib.sha256((src/(scene+'.npz')).read_bytes()).hexdigest())))
    shared=WORK/'maps/known';shared.mkdir(exist_ok=True)
    for ext in ['.json','.npz']:
        link=shared/(scene+ext)
        if not link.exists():link.symlink_to(src/(scene+ext))
        assert link.resolve()==(src/(scene+ext)).resolve()
    tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,v=verts,f=faces,owners=owners);tmp.replace(dest)
    print(scene,cnt,len(faces),len(samples48),flush=True)
def main():
    import concurrent.futures
    def wait(s):
        deadline=time.monotonic()+10800
        while not (WORK/'maps/ovsg'/(s+'.json')).exists():
            if time.monotonic()>deadline:raise RuntimeError(s)
            time.sleep(3)
        build(s)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(wait,SCENES))
if __name__=='__main__':main()

