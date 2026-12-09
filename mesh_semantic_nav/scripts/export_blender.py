"""Run via Blender --background --disable-autoexec --python THIS -- --input ..."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import bpy
import numpy as np


def clean(x):
    if x is None or isinstance(x,(bool,int,float,str)): return x
    if hasattr(x,'to_dict'): return {str(k):clean(v) for k,v in x.to_dict().items()}
    if hasattr(x,'to_list'): return [clean(v) for v in x.to_list()]
    return str(x)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True)
    p.add_argument('--frame',type=int,default=220); a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    source=Path(a.input); out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    before=hashlib.sha256(source.read_bytes()).hexdigest(); started=time.perf_counter()
    bpy.context.preferences.filepaths.use_scripts_auto_execute=False
    bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False,use_scripts=False)
    remapped=[]
    for obj in bpy.context.scene.objects:
        for modifier in obj.modifiers:
            if modifier.type=='SOFT_BODY':
                cache=modifier.point_cache; old=cache.filepath
                prefix='/storage/users/linzhaorui/long_horizon_real2sim/runs/stage1'
                new=old.replace(prefix,'/storage/shared/linzhaorui-stage1',1)
                if old.startswith(prefix) and Path(new).is_dir():
                    cache.filepath=new; remapped.append({'object':obj.name,'old':old,'read_from':new})
    scene=bpy.context.scene; scene.frame_set(a.frame)
    deps=bpy.context.evaluated_depsgraph_get(); scale=scene.unit_settings.scale_length
    vertices=[]; triangles=[]; ids=[]; rows=[]; cursor=0
    for obj in sorted(scene.objects,key=lambda o:o.name):
        index=len(rows)
        row={'name':obj.name,'type':obj.type,'custom_properties':{k:clean(v) for k,v in obj.items() if k!='_RNA_UI'},
             'matrix_world':np.asarray(obj.matrix_world).tolist(),'parent':obj.parent.name if obj.parent else None,
             'materials':[s.material.name if s.material else None for s in obj.material_slots]}
        rows.append(row)
        if obj.type!='MESH': continue
        evaluated=obj.evaluated_get(deps); mesh=evaluated.to_mesh(); mesh.calc_loop_triangles()
        xyz=np.empty((len(mesh.vertices),3),np.float32); mesh.vertices.foreach_get('co',xyz.ravel())
        face=np.empty((len(mesh.loop_triangles),3),np.int32); mesh.loop_triangles.foreach_get('vertices',face.ravel())
        matrix=np.asarray(evaluated.matrix_world); world=(xyz@matrix[:3,:3].T+matrix[:3,3])*scale
        vertices.append(world); triangles.append(face+cursor); ids.extend([index]*len(face)); cursor+=len(world)
        row['evaluated_triangles']=len(face); evaluated.to_mesh_clear()
    np.savez_compressed(out/'geometry.npz',vertices=np.concatenate(vertices),triangles=np.concatenate(triangles),object_ids=np.asarray(ids,np.int32))
    inventory={'source':str(source),'source_sha256':before,'frame_current':a.frame,'blender_version':bpy.app.version_string,
               'coordinates':'metres_Z_up','scale_applied':scale,'objects':rows,'cache_remaps':remapped,
               'elapsed_s':time.perf_counter()-started}
    (out/'inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=before: raise RuntimeError('Source changed during export')
    print(json.dumps({'exported_vertices':cursor,'triangles':len(ids),'source_sha256':before,'seconds':inventory['elapsed_s']}))


if __name__=='__main__': main()
