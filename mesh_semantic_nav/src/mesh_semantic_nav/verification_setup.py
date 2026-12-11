"""Prepare the shared verification configuration and optional physical markers."""
from pathlib import Path
import numpy as np

from .revalidation import Check, Revalidation
from .semantic_sensors import Landmark, MarkerObserver, SemanticPoseProvider
from .viewpoints import MeshVisibility


def setup(sim, grids, profile, config, start, floor, directory=None):
    landmarks = [Landmark(r['id'],r['size'],str(r['floor']),np.asarray(r['world_from_marker'],float),r.get('entity'))
                 for r in config['landmarks']]
    if len({tag.id for tag in landmarks}) != len(landmarks):
        raise ValueError('Landmark IDs must be unique')
    observer=MarkerObserver(landmarks)
    drive=profile.drive_geometry
    provider=SemanticPoseProvider(grids,start,floor,observer,
                                  drive.get('wheel_radius_m',.03),drive.get('wheel_base_m',.1125))
    checks=[]
    for row in config.get('checks', []):
        floor_id=str(row['floor'])
        grid=grids[floor_id]
        cells=tuple(dict.fromkeys(grid.cell(xy) for xy in row.get('check_xy',())))
        checks.append(Check(row['id'],floor_id,tuple(row['xy']),row['yaw'],cells,row.get('entity'),
                            tuple(row['alternative_xy']) if 'alternative_xy' in row else None))
    policy=config.get('policy','decision')
    revalidation=Revalidation(checks,observer,policy=policy,
                              alternatives=config.get('alternative_intents',())) if checks else None
    target=config.get('visible_target')
    view=MeshVisibility(target,camera_height=.22+sim.nominal_z) if target else None
    sim.enable_rgbd(Path(directory)/'rgbd' if directory else None,software=config.get('camera')=='software')
    return {'revalidation':revalidation,'pose_provider':provider,'visibility':view}


def export_markers(path, landmarks):
    """Add pixel-visible, non-colliding markers to the programmatic test USD."""
    import cv2
    from pxr import Gf, Usd, UsdGeom, UsdShade
    stage=Usd.Stage.Open(str(path))
    material={}
    for name,value in (('black',.005),('white',1.)):
        mat=UsdShade.Material.Define(stage,'/World/MarkerMaterials/'+name)
        shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        for key in ('diffuseColor','emissiveColor'):
            from pxr import Sdf
            shader.CreateInput(key,Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(value,value,value))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        material[name]=mat
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for row in landmarks:
        n=row['id']; s=row['size']
        parent=UsdGeom.Xform.Define(stage,f'/World/VerificationMarkers/m_{n}')
        parent.GetPrim().SetCustomDataByKey('verificationEntity',row.get('entity',''))
        initial=np.asarray(row['world_from_marker'],float)
        parent.AddTransformOp().Set(Gf.Matrix4d(*initial.T.ravel().tolist()))
        bits=cv2.aruco.generateImageMarker(dictionary,n,6)
        for key in ('black','white'):
            vertices=[]
            def patch(x0,y0,x1,y1,z):
                vertices.extend([(x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z)])
            if key=='white':
                patch(-s*.65,-s*.65,s*.65,s*.65,-.002)
            for r,c in np.argwhere((bits>0)==(key=='white')):
                x=-s/2+c*s/6
                y=s/2-(r+1)*s/6
                patch(x,y,x+s/6,y+s/6,0.)
            mesh=UsdGeom.Mesh.Define(stage,str(parent.GetPath())+'/'+key)
            mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in vertices])
            mesh.CreateFaceVertexCountsAttr([4]*(len(vertices)//4))
            mesh.CreateFaceVertexIndicesAttr(list(range(len(vertices))))
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreateDoubleSidedAttr(True)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material[key])
    stage.GetRootLayer().Save()
