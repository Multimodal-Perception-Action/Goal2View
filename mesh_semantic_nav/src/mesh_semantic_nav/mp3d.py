"""MP3D semantic triangle mesh importer with explicit axis and level checks."""
from pathlib import Path
import numpy as np
from .types import Entity,Floor,habitat_to_zup
from .bundle import MapBundle,file_hash


def read_house(path):
    levels={}; regions={}; categories={}; objects={}
    for line in Path(path).read_text().splitlines():
        t=line.split()
        if not t: continue
        if t[0]=='L': levels[t[1]]={'position':list(map(float,t[4:7]))}
        elif t[0]=='R': regions[t[1]]={'level':t[2],'label':t[5],'floor_z':float(t[8])}
        elif t[0]=='C': categories[t[1]]=t[3].replace('#',' ')
        elif t[0]=='O': objects[int(t[1])]={'region':t[2],'category':t[3],'center':list(map(float,t[4:7]))}
    return levels,regions,categories,objects


def read_semantic_ply(path):
    with open(path,'rb') as f:
        header=[]
        while True:
            line=f.readline()
            if not line: raise ValueError('Truncated PLY header')
            header.append(line.decode('ascii').strip())
            if line.strip()==b'end_header': break
        offset=f.tell()
    expected=['property float x','property float y','property float z','property uchar red','property uchar green','property uchar blue']
    if 'format binary_little_endian 1.0' not in header: raise ValueError('Unsupported PLY encoding')
    vi=next(i for i,x in enumerate(header) if x.startswith('element vertex'))
    fi=next(i for i,x in enumerate(header) if x.startswith('element face'))
    if header[vi+1:fi]!=expected or header[fi+1:-1]!=['property list uchar int vertex_indices','property int object_id']:
        raise ValueError('Unexpected PLY schema; refusing guessed offsets')
    nv,nf=int(header[vi].split()[-1]),int(header[fi].split()[-1])
    vd=np.dtype([('xyz','<f4',(3,)),('rgb','u1',(3,))])
    fd=np.dtype([('count','u1'),('indices','<i4',(3,)),('entity','<i4')])
    vertices=np.memmap(path,dtype=vd,mode='r',offset=offset,shape=(nv,))
    faces=np.memmap(path,dtype=fd,mode='r',offset=offset+nv*vd.itemsize,shape=(nf,))
    if not np.all(faces['count']==3): raise ValueError('Nontriangular face in fixed triangle format')
    return np.array(vertices['xyz'],dtype=np.float64),np.array(faces['indices']),np.array(faces['entity'])


def import_mp3d(ply_path,house_path):
    levels,regions,categories,objects=read_house(house_path)
    vertices,faces,object_ids=read_semantic_ply(ply_path)
    errors={'identity':[],'habitat_y_up_to_z_up':[]}
    for eid in list(objects)[:40]:
        selected=faces[object_ids==eid]
        if not len(selected): continue
        points=vertices[np.unique(selected)]; center=(points.min(0)+points.max(0))/2
        reference=np.asarray(objects[eid]['center'])
        errors['identity'].append(float(np.linalg.norm(center-reference)))
        errors['habitat_y_up_to_z_up'].append(float(np.linalg.norm(habitat_to_zup(center)-reference)))
    medians={k:float(np.median(v)) for k,v in errors.items() if v}
    if len(medians)!=2: raise ValueError('Insufficient entity correspondence for coordinate verification')
    selected=min(medians,key=medians.get); other=max(medians,key=medians.get)
    if medians[selected]>.5 or medians[selected]>.5*medians[other]: raise ValueError('Ambiguous axis alignment: '+str(medians))
    if selected=='habitat_y_up_to_z_up': vertices=habitat_to_zup(vertices)
    unique=np.unique(object_ids); entities=[]; floor_entities={lid:[] for lid in levels}; floor_heights={lid:[] for lid in levels}
    for ident in unique:
        record=objects.get(int(ident),{}); region=regions.get(record.get('region'),{})
        floor=region.get('level','unknown'); label=categories.get(record.get('category'),'unknown')
        eid=f'mp3d_object_{ident}'
        entities.append(Entity(eid,label,[label],floor,None,properties={'source':'official_MP3D_object_annotation','region':record.get('region')}))
        if label=='floor' and floor in floor_entities:
            floor_entities[floor].append(eid); floor_heights[floor].append(record['center'][2])
    # Level centroids are not floor heights. Use annotated floor-object geometry.
    floors=[Floor(lid,float(np.median(floor_heights[lid])),floor_entities[lid]) for lid in levels if floor_heights[lid]]
    indices=np.searchsorted(unique,object_ids).astype(np.int32)
    metadata={'source':'MP3D semantic mesh','source_sha256':file_hash(ply_path),'house_sha256':file_hash(house_path),
              'coordinate_transform':selected,'axis_check_median_error_m':medians,'floor_height_status':'nominal_from_floor_annotations_requires_terrain_validation',
              'cross_floor_links':'unverified; no invented elevator or reception entity'}
    bundle=MapBundle(vertices,faces,indices,entities,floors,metadata=metadata)
    return bundle,{'levels':len(floors),'triangles':len(faces),'entities':len(entities),'coordinate_check':medians,
                  'stairs_entities':[e.id for e in entities if 'stair' in e.label],
                  'reception_entities':[e.id for e in entities if 'reception' in e.label],
                  'navigation_capability_status':'pending_physical_controller_validation'}
