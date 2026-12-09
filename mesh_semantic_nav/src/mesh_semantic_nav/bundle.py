"""Portable, hashed map packages; all mesh/entity references survive reload."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import numpy as np
from .types import Entity, Floor, Connection, digest


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


class MapBundle:
    schema = 1

    def __init__(self, vertices, triangles, face_entities, entities, floors, connections=(), metadata=None):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int32)
        self.face_entities = np.asarray(face_entities, dtype=np.int32)
        self.entities = list(entities)
        self.floors = list(floors)
        self.connections = list(connections)
        self.metadata = metadata or {}
        self.validate()

    def validate(self):
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not np.isfinite(self.vertices).all():
            raise ValueError('Invalid vertices')
        if self.triangles.ndim != 2 or self.triangles.shape[1] != 3: raise ValueError('Invalid triangles')
        if len(self.triangles) != len(self.face_entities): raise ValueError('Face/entity mismatch')
        if len(self.triangles) and (self.triangles.min() < 0 or self.triangles.max() >= len(self.vertices)):
            raise ValueError('Invalid vertex reference')
        if len(self.face_entities) and (self.face_entities.min() < 0 or self.face_entities.max() >= len(self.entities)):
            raise ValueError('Invalid entity reference')
        if len({e.id for e in self.entities}) != len(self.entities): raise ValueError('Duplicate entity ID')
        ids = {e.id for e in self.entities}
        if any(not set(f.entity_ids) <= ids for f in self.floors): raise ValueError('Unknown floor geometry')

    @property
    def catalog(self): return {e.id: asdict(e) for e in self.entities}

    @property
    def fingerprint(self):
        h = hashlib.sha256(self.vertices.tobytes() + self.triangles.tobytes() + self.face_entities.tobytes())
        h.update(digest(self.catalog).encode())
        h.update(digest([asdict(f) for f in self.floors] + [asdict(c) for c in self.connections]).encode())
        return h.hexdigest()

    def entity(self, entity_id):
        for e in self.entities:
            if e.id == entity_id: return e
        raise KeyError(entity_id)

    def triangles_for(self, entity_id):
        i = next(i for i, e in enumerate(self.entities) if e.id == entity_id)
        return self.vertices[self.triangles[self.face_entities == i]]

    def revise_entity(self,entity_id,transform=None,yaw=None):
        """Explicit offline map revision, not a sensor permission to erase walls."""
        entity=self.entity(entity_id); index=self.entities.index(entity)
        if transform is not None:
            transform=np.asarray(transform,float)
            if transform.shape!=(4,4) or not np.allclose(transform[3],[0,0,0,1]): raise ValueError('Rigid homogeneous transform required')
            rotation=transform[:3,:3]
            if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6) or np.linalg.det(rotation)<0: raise ValueError('No scale or reflection allowed')
            selected=self.face_entities==index; faces=self.triangles[selected]
            used,inverse=np.unique(faces,return_inverse=True)
            changed=self.vertices[used]@rotation.T+transform[:3,3]
            offset=len(self.vertices); self.vertices=np.concatenate([self.vertices,changed])
            self.triangles[selected]=inverse.reshape(-1,3)+offset
            self.metadata['geometry_version']=self.metadata.get('geometry_version',1)+1
        if yaw is not None: entity.yaw=float(yaw)
        entity.version+=1; self.validate()

    def save(self, directory):
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(p / 'mesh.npz', vertices=self.vertices, triangles=self.triangles,
                            face_entities=self.face_entities)
        payload = {'schema': self.schema, 'frame': 'metres_Z_up', 'mask_axes': 'row_y_col_x',
                   'entities': [asdict(e) for e in self.entities], 'floors': [asdict(f) for f in self.floors],
                   'connections': [asdict(c) for c in self.connections], 'metadata': self.metadata,
                   'map_hash': self.fingerprint, 'mesh_file_hash': file_hash(p / 'mesh.npz')}
        (p / 'manifest.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        return p

    @classmethod
    def load(cls, directory):
        p = Path(directory)
        m = json.loads((p / 'manifest.json').read_text(encoding='utf-8'))
        if m['schema'] != cls.schema or m['frame'] != 'metres_Z_up': raise ValueError('Unsupported schema/frame')
        if file_hash(p / 'mesh.npz') != m['mesh_file_hash']: raise ValueError('Geometry checksum failed')
        with np.load(p / 'mesh.npz', allow_pickle=False) as a:
            result = cls(a['vertices'], a['triangles'], a['face_entities'],
                         [Entity(**e) for e in m['entities']], [Floor(**f) for f in m['floors']],
                         [Connection(**c) for c in m['connections']], m['metadata'])
        if result.fingerprint != m['map_hash']: raise ValueError('Semantic/geometry checksum failed')
        return result


def from_audit(directory, annotations):
    """Import evaluated audit geometry. object_ids index ALL inventory rows."""
    p = Path(directory)
    inventory = json.loads((p / 'inventory.json').read_text(encoding='utf-8'))
    rows = inventory['objects']
    a = np.load(p / 'geometry.npz', allow_pickle=False)
    entities, by_id, object_to_entity = [], {}, {}
    for i, row in enumerate(rows):
        if row['type'] != 'MESH': continue
        raw = str(row.get('custom_properties', {}).get('asset_id', row['name']))
        eid = annotations.get('merge', {}).get(raw, raw)
        if eid not in by_id:
            entry = annotations.get('entities', {}).get(eid, {})
            by_id[eid] = len(entities)
            entities.append(Entity(eid, entry.get('label', eid), entry.get('aliases', []),
                                   entry.get('floor', '0'), entry.get('yaw'),
                                   properties={'semantic_source': entry.get('source', 'asset_id_unverified')}))
        entities[by_id[eid]].source_objects.append(row['name'])
        object_to_entity[i] = by_id[eid]
    f = np.array([object_to_entity[int(i)] for i in a['object_ids']], np.int32)
    return MapBundle(a['vertices'], a['triangles'], f, entities,
                     [Floor(**x) for x in annotations['floors']],
                     [Connection(**x) for x in annotations.get('connections', [])],
                     {'source': inventory.get('source', {}), 'source_sha256': inventory.get('source_sha256'),
                      'frame':inventory.get('frame_current'), 'audit_path': str(p),
                      'annotations': annotations, 'scale_status': 'source_metric_not_independently_calibrated'})
