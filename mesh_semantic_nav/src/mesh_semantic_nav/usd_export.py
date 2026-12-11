"""Write identical evaluated triangles into a static, concave USD physics scene."""
from pathlib import Path
import numpy as np


def export_usd(bundle, path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, Sdf, Vt
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage,1.)
    root = UsdGeom.Xform.Define(stage,'/World'); stage.SetDefaultPrim(root.GetPrim())
    if bundle.metadata.get('physical_elevator'):
        import json
        root.GetPrim().CreateAttribute('meshnav:elevator_configuration',Sdf.ValueTypeNames.String).Set(json.dumps(bundle.metadata['physical_elevator']))
    UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(1500.)
    material = UsdPhysics.MaterialAPI.Apply(stage.DefinePrim('/World/PhysicsMaterial','Material'))
    material.CreateStaticFrictionAttr(.8); material.CreateDynamicFrictionAttr(.7); material.CreateRestitutionAttr(0.)
    support_ids={eid for floor in bundle.floors for eid in floor.entity_ids}
    support_ids.update(eid for link in bundle.connections for eid in link.geometry_ids)
    for i, entity in enumerate(bundle.entities):
        if entity.properties.get('physical_event_actor'):
            continue
        faces = bundle.triangles[bundle.face_entities==i]
        if not len(faces): continue
        used, inverse = np.unique(faces,return_inverse=True)
        mesh = UsdGeom.Mesh.Define(stage,f'/World/geometry/entity_{i}')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(bundle.vertices[used].astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([3]*len(faces)); mesh.CreateFaceVertexIndicesAttr(inverse.astype(int).tolist())
        mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(.42+.1*(i%3), .48+.08*(i%4), .45+.05*(i%5))])
        mesh.GetPrim().CreateAttribute('meshnav:entity_id',Sdf.ValueTypeNames.String).Set(entity.id)
        mesh.GetPrim().CreateAttribute('meshnav:support_surface',Sdf.ValueTypeNames.Bool).Set(entity.id in support_ids)
        if entity.id in {'room_ceiling','ceiling_beams','ceiling_luminaires'}:
            mesh.CreateVisibilityAttr('invisible')
            mesh.GetPrim().CreateAttribute('meshnav:render_cutaway_only',Sdf.ValueTypeNames.Bool).Set(True)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(material.GetPrim()),materialPurpose='physics')
    # Isaac Lab's official height scanner consumes one merged triangle mesh.
    # This sensor-only copy has NO collision API; physical meshes above remain
    # exact concave triangle meshes with entity IDs, never convex room hulls.
    scan=UsdGeom.Mesh.Define(stage,'/World/height_scan_mesh')
    scan.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(bundle.vertices.astype(np.float32)))
    scan.CreateFaceVertexCountsAttr([3]*len(bundle.triangles))
    scan.CreateFaceVertexIndicesAttr(bundle.triangles.ravel().astype(int).tolist())
    scan.CreateSubdivisionSchemeAttr('none'); scan.CreateVisibilityAttr('invisible')
    stage.GetRootLayer().Save()
    return str(path)
