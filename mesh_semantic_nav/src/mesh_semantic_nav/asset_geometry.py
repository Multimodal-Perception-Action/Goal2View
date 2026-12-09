"""Read differential-drive dimensions from authored robot collision geometry."""
import numpy as np


def wheel_geometry(stage, root_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    root=stage.GetPrimAtPath(root_path)
    cache=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
    wheels=[]
    for name in ['left_wheel','right_wheel']:
        wheel=stage.GetPrimAtPath(root_path+'/'+name); bounds=[]
        for prim in Usd.PrimRange(wheel,Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                box=cache.ComputeRelativeBound(prim,root).ComputeAlignedBox()
                if not box.IsEmpty(): bounds.append((np.array(box.GetMin()),np.array(box.GetMax())))
        if not bounds: raise ValueError('Wheel collision geometry missing: '+name)
        lo=np.min([x[0] for x in bounds],0); hi=np.max([x[1] for x in bounds],0)
        wheels.append({'name':name,'center':((lo+hi)/2).tolist(),'radius':float((hi[2]-lo[2])/2)})
    radius=float(np.mean([w['radius'] for w in wheels]))
    track=float(np.linalg.norm(np.array(wheels[0]['center'])[:2]-np.array(wheels[1]['center'])[:2]))
    if radius<=0 or track<=0: raise ValueError('Invalid measured drive geometry')
    return {'wheel_radius_m':radius,'wheel_base_m':track,'wheels':wheels,
            'source':'USD collision wheel bounds in nominal horizontal stance'}
