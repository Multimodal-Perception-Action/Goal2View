"""Read-only source grouping for scene 2/3; keeps every evaluated triangle.

Known labels follow source asset IDs/object-part names, not VLM guesses. Source
parts without an audited semantic group remain explicit unclassified geometry.
"""
from pathlib import Path
import argparse, json, re, time
from dataclasses import asdict
import numpy as np
from scipy.ndimage import label, distance_transform_edt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mesh_semantic_nav.bundle import MapBundle, file_hash
from mesh_semantic_nav.types import Entity, Floor, RobotProfile
from mesh_semantic_nav.geometry import build_grid


def group_object(scene, obj):
    name=obj['name']; asset=obj['custom_properties'].get('asset_id')
    if scene=='2':
        if name.startswith(('Floor_structural_slab','Floor_tile_','Door_recess_floor')): return 'floor'
        return str(asset or name)
    patterns=[('floor',r'^(Floor_solid_slab|Stone_floor_tile_)'),
        ('round_table_1',r'^Front_round_table_'),('round_table_2',r'^Screen_side_round_table_'),
        ('stool_1',r'^Central_round_stool_'),('stool_2',r'^Display_wall_round_stool_'),
        ('stool_3',r'^Foreground_saddle_stool_'),('stool_4',r'^White_stool_'),
        ('refrigerator',r'^(Fridge_|White_under_counter_fridge_)'),
        ('rear_door',r'^(Rear_service_door_leaf|Door_handle)$'),
        ('workbench',r'^Back_workbench_surface$'),('fire_cabinet',r'^Fire_cabinet_')]
    for eid,pattern in patterns:
        if re.search(pattern,name):return eid
    return 'unclassified_geometry'


def semantics(scene,eid):
    if scene=='2':
        special={'floor':('地面',['floor']),'glass_cabinet':('玻璃柜',['玻璃柜','glass cabinet']),
            'service_cart':('服务推车',['服务推车','service cart']),
            'doorway_curtain':('门帘',['门帘','doorway curtain'])}
        if eid in special:return special[eid]
        if re.fullmatch(r'table_[LR]\d+',eid):return (f'餐桌{eid[6:]}',[f'餐桌{eid[6:]}','餐桌','table'])
        if re.fullmatch(r'table_[LR]\d+_chair\d+',eid):return (f'餐椅{eid[6:]}',[f'餐椅{eid[6:]}','餐椅','椅子','chair'])
        if eid.startswith('spindle_chair_'):return ('靠背椅'+eid.rsplit('_',1)[1],['靠背椅','椅子'])
        return eid,[eid]
    special={'floor':('地面',['floor']),'round_table_1':('圆桌1',['圆桌1','第一张圆桌','round table 1']),
        'round_table_2':('圆桌2',['圆桌2','第二张圆桌','round table 2']),
        'refrigerator':('冰箱',['冰箱','refrigerator']),'rear_door':('后门',['后门','门','rear door']),
        'workbench':('工作台',['工作台','workbench']),'fire_cabinet':('消防柜',['消防柜']),
        'unclassified_geometry':('其他未分类几何',['unclassified geometry'])}
    if eid in special:return special[eid]
    if eid.startswith('stool_'):return ('凳子'+eid[-1],['凳子'+eid[-1],'凳子','stool'])
    return eid,[eid]


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();r=Path(a.root);out=Path(a.output);out.mkdir(exist_ok=False,parents=True)
    input_root=r/'artifacts/semantic-pilot-inputs-20261113'
    profile_path=r/'artifacts/cache-56-region-cache-v1/robot_profile.json'
    profile=RobotProfile(**json.loads(profile_path.read_text()));scenes=[]
    for scene in ['1','2','3']:
        began=time.perf_counter();(out/'status.json').write_text(json.dumps({'state':'running','scene':scene}))
        if scene=='1':
            bundle_path=r/'artifacts/scene1-map';b=MapBundle.load(bundle_path)
        else:
            audit=input_root/f'scene{scene}-evaluated';inventory=json.loads((audit/'inventory.json').read_text())
            mapping={};entities=[];by_id={}
            for i,obj in enumerate(inventory['objects']):
                if obj['type']!='MESH':continue
                eid=group_object(scene,obj)
                if eid not in by_id:
                    name,aliases=semantics(scene,eid);by_id[eid]=len(entities)
                    entities.append(Entity(eid,name,aliases,'0',None,properties={
                        'semantic_source':'source_asset_id_or_named_object_parts',
                        'review_status':'assistant_geometry_review_not_human_truth'}))
                mapping[i]=by_id[eid];entities[by_id[eid]].source_objects.append(obj['name'])
            with np.load(audit/'geometry.npz') as arrays:
                lookup=np.full(len(inventory['objects']),-1,np.int32)
                for i,j in mapping.items():lookup[i]=j
                face_entities=lookup[arrays['object_ids']];assert (face_entities>=0).all()
                b=MapBundle(arrays['vertices'],arrays['triangles'],face_entities,entities,[Floor('0',0.,['floor'])],
                    metadata={'source_sha256':inventory['source_sha256'],'evaluated_geometry_sha256':file_hash(audit/'geometry.npz'),
                              'frame':220,'grouping_version':'source_parts_v1','all_triangles_retained':True,
                              'semantic_completeness':'partial_source_labeled_catalog; residual geometry kept',
                              'units':'metres_Z_up'})
            bundle_path=out/f'scene{scene}-map';b.save(bundle_path)
        grid=build_grid(b,'0',profile,.08);labels,n=label(grid.free)
        if not n:raise ValueError('No traversable component: '+scene)
        counts=np.bincount(labels.ravel());counts[0]=0;largest=labels==counts.argmax()
        clearance=distance_transform_edt(largest);start=np.unravel_index(clearance.argmax(),clearance.shape)
        xy=list(map(float,grid.xy(start)))
        np.savez_compressed(out/f'scene{scene}-grid.npz',origin=grid.origin,resolution=grid.resolution,
            supported=grid.supported,static_blocked=grid.static_blocked,dynamic_blocked=grid.dynamic_blocked,z=grid.z)
        if scene=='1':roles={'primary':'tea_table','secondary':'display_cabinet','reference':'door_leaf',
            'candidates':['guest_chair_1','guest_chair_2','guest_chair_3','host_chair'],'candidate_label':'椅子'}
        elif scene=='2':roles={'primary':'table_L1','secondary':'glass_cabinet','reference':'service_cart',
            'candidates':['table_L1_chair1','table_L1_chair2','table_L1_chair3','table_L1_chair4'],'candidate_label':'餐椅'}
        else:roles={'primary':'round_table_1','secondary':'refrigerator','reference':'rear_door',
            'candidates':['stool_1','stool_2','stool_3','stool_4'],'candidate_label':'凳子'}
        for eid in [roles['primary'],roles['secondary'],roles['reference'],*roles['candidates']]:b.entity(eid)
        spec={'id':'scene'+scene,'split':'development' if scene=='1' else 'held_out_pilot',
            'bundle':str(bundle_path),'robot_profile':str(profile_path),'floor':'0','start_xyyaw':xy+[0.],
            'start_selection':'max clearance in largest static free component, before language outcomes',
            'audit_status':'source_geometry_and_catalog_reviewed','roles':roles,
            'missing_object_label':'直升机','missing_reference_label':'钢琴'}
        scenes.append(spec)
        fig,ax=plt.subplots(figsize=(9,8));ax.imshow(grid.free,origin='lower',extent=[grid.origin[0],grid.origin[0]+grid.free.shape[1]*grid.resolution,
            grid.origin[1],grid.origin[1]+grid.free.shape[0]*grid.resolution],cmap='Greys_r',vmin=0,vmax=1)
        for eid in [roles['primary'],roles['secondary'],roles['reference'],*roles['candidates']]:
            xyz=b.triangles_for(eid).reshape(-1,3);lo,hi=xyz.min(0),xyz.max(0)
            ax.add_patch(plt.Rectangle(lo[:2],*(hi-lo)[:2],fill=False,color='tab:orange'))
            ax.text(*(lo[:2]+hi[:2])/2,eid,fontsize=7,color='tab:blue')
        ax.plot(*xy,'r*',markersize=12);ax.set_aspect('equal');ax.set_title('Scene '+scene+' / source geometry and selected catalog roles')
        fig.savefig(out/f'scene{scene}-overview.png',dpi=130,bbox_inches='tight');plt.close(fig)
        (out/f'scene{scene}-audit.json').write_text(json.dumps({'entities':len(b.entities),'triangles':len(b.triangles),
            'map_hash':b.fingerprint,'grid_shape':grid.free.shape,'free_cells':int(grid.free.sum()),'components':int(n),
            'largest_component':int(largest.sum()),'source_roles':{e:b.entity(e).source_objects for e in [roles['primary'],roles['secondary'],roles['reference'],*roles['candidates']]},
            'elapsed_s':time.perf_counter()-began},ensure_ascii=False,indent=2))
        print(json.dumps({'scene':scene,'entities':len(b.entities),'free_cells':int(grid.free.sum()),'start':xy,'elapsed_s':time.perf_counter()-began}),flush=True)
    (out/'scene_config.json').write_text(json.dumps({'schema':1,'scenes':scenes},ensure_ascii=False,indent=2))
    (out/'status.json').write_text(json.dumps({'state':'finished','scenes':['1','2','3']}))

if __name__=='__main__':main()
