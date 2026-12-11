"""Station observability using first-hit semantic pixels from the known triangle mesh."""
import math
import numpy as np

def pixel_overlap(surface, eyes, owner):
    h, hfov, vfov = surface.camera
    centers = np.asarray(eyes, dtype=np.float32).copy()
    centers[:, 1] += h
    obj = np.median(surface.rays.samples[int(owner)], axis=0)
    aim = obj - centers
    yaw = np.arctan2(aim[:, 2], aim[:, 0])
    # A horizontal pinhole camera, using the actual FOV. No RGB or point annotations.
    ux = (np.arange(23)+.5)/23*2-1
    vy = 1-(np.arange(19)+.5)/19*2
    xx, yy = np.meshgrid(ux,vy)
    central = (np.abs(xx.ravel())<=.60) & (np.abs(yy.ravel())<=.60)
    xx = xx.ravel()*math.tan(hfov/2)
    yy = yy.ravel()*math.tan(vfov/2)
    result = []
    for i in range(0,len(centers),64):
        angle = yaw[i:i+64,None]
        dx = np.cos(angle) - xx*np.sin(angle)
        dz = np.sin(angle) + xx*np.cos(angle)
        dirs=np.stack([dx,np.broadcast_to(yy,dx.shape),dz],axis=-1).astype('f4')
        origins=np.broadcast_to(centers[i:i+len(angle),None,:],dirs.shape)
        ids=surface.rays.scene.run(np.ascontiguousarray(origins.reshape(-1,3)),
                                   np.ascontiguousarray(dirs.reshape(-1,3)))
        ids=np.asarray(ids).reshape(dx.shape)
        mask=(ids>=0) & (surface.rays.owners[ids.clip(min=0)]==owner)
        intersection=(mask & central).sum(axis=1)
        union=(mask | central).sum(axis=1)
        result.extend(intersection/union)
    return np.array(result,dtype=np.float32)

def catalog(surface, category, points, owners, islands):
    cache=surface.__dict__.setdefault('camera_support_atlas',{})
    if category in cache:return cache[category]
    quality=np.zeros(len(points),'f4')
    # Collapse close-by 3-D points for ray casting, preserving owner and island.
    for owner in np.unique(owners):
        ix=np.flatnonzero(owners==owner)
        keys=np.column_stack((islands[ix],np.floor(points[ix]/.12))).astype('i4')
        _,first,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True)
        quality[ix]=pixel_overlap(surface,points[ix[first]],int(owner))[inv]
    cache[category]=quality
    return quality
