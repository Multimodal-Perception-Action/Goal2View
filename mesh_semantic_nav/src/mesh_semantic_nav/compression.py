"""Budgeted portable policy maps; decoders never consult a full-map side channel."""
import json
import struct
import zlib
import base64
from pathlib import Path
import numpy as np
from .types import Grid
from .types import digest
from .grid_codec import GRID_MAGIC, decode_full_grid


MAGIC = b'MSN1'


def coarse_geometry(metadata):
    """Keep entity identities but explicitly approximate semantic footprints.

    This never alters the conservative occupancy grid. Semantic accuracy may
    change and must be evaluated separately; no hidden full-map fallback exists.
    """
    import shapely
    from shapely.geometry import box
    result=dict(metadata);result['geometry']={};result['geometry_quality']={}
    for eid,encoded in metadata.get('geometry',{}).items():
        geometry=shapely.from_wkb(bytes.fromhex(encoded))
        result['geometry'][eid]=(box(*geometry.bounds) if not geometry.is_empty else geometry).wkb_hex
        result['geometry_quality'][eid]='bbox'
    return result


def encode(metadata, free, selected, tile=4):
    h, w = free.shape
    coarse = []
    detailed = []
    for r in range(0, h, tile):
        for c in range(0, w, tile):
            block = free[r:r+tile, c:c+tile]
            coarse.append(bool(block.all()))
            if (r//tile, c//tile) in selected:
                detailed.append([r, c, block.shape[0], block.shape[1], np.packbits(block.ravel()).tolist()])
    payload = {'metadata': metadata, 'shape': [h, w], 'tile': tile,
               'coarse': np.packbits(coarse).tolist(), 'details': detailed}
    return MAGIC+zlib.compress(json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode(), 9)


def decode(data):
    if data.startswith(GRID_MAGIC):
        return {}, decode_full_grid(data)
    if data[:4] != MAGIC: raise ValueError('Unknown budgeted-map schema')
    payload = json.loads(zlib.decompress(data[4:]))
    h, w = payload['shape']; tile = payload['tile']; free = np.zeros((h, w), bool)
    coarse = np.unpackbits(np.array(payload['coarse'], np.uint8)); k = 0
    for r in range(0, h, tile):
        for c in range(0, w, tile): free[r:r+tile, c:c+tile] = coarse[k]; k += 1
    for r, c, bh, bw, packed in payload['details']:
        free[r:r+bh, c:c+bw] = np.unpackbits(np.array(packed, np.uint8))[:bh*bw].reshape(bh, bw)
    return payload['metadata'], free


def compress(grid, metadata, ratio, strategy, route_cells=(), detour_cells=(), tile=4):
    if not 0 < ratio <= 1: raise ValueError('Invalid budget')
    if strategy not in {'geometry', 'route', 'route_detour'}: raise ValueError('Invalid compression strategy')
    meta = dict(metadata, origin=grid.origin, resolution=grid.resolution, floor=grid.floor, z=grid.z)
    free = grid.free
    tiles = [(r//tile, c//tile) for r in range(0, free.shape[0], tile) for c in range(0, free.shape[1], tile)]
    full = encode(meta, free, set(tiles), tile); budget = int(len(full)*ratio)
    if ratio == 1:
        return full, {'status':'ok','bytes':len(full),'budget':budget,'full_bytes':len(full),
                      'ratio_actual':1.,'retained_tiles':len(tiles),'strategy':strategy}
    base = encode(meta, free, set(), tile)
    original_meta=meta
    if len(base)>budget and meta.get('geometry'):
        meta=coarse_geometry(meta);base=encode(meta,free,set(),tile)
    if len(base) > budget:
        return None, {'status': 'infeasible_metadata_budget', 'budget': budget, 'minimum': len(base), 'full_bytes': len(full)}
    route = {(r//tile, c//tile) for r, c in route_cells}
    detour = {(r//tile, c//tile) for r, c in detour_cells}
    def rank(rc):
        r, c = rc; block = free[r*tile:(r+1)*tile, c*tile:(c+1)*tile]
        detail = int(block.any() and not block.all())
        importance = 3 if strategy != 'geometry' and rc in route else 2 if strategy == 'route_detour' and rc in detour else 0
        return -importance, -detail, rc
    selected = set(); data = base
    for rc in sorted(tiles, key=rank):
        candidate = encode(meta, free, selected | {rc}, tile)
        if len(candidate) <= budget: selected.add(rc); data = candidate
    # Restore semantic geometry with the remaining REAL bytes, prioritizing
    # entities close to statically selected routes; no dynamic event is read.
    if 'geometry_quality' in meta:
        import shapely
        from shapely.geometry import MultiPoint
        route_shape=MultiPoint([grid.xy(c) for c in route_cells]) if route_cells else None
        detour_shape=MultiPoint([grid.xy(c) for c in detour_cells]) if detour_cells else None
        originals={e:shapely.from_wkb(bytes.fromhex(w)) for e,w in original_meta['geometry'].items()}
        def entity_rank(e):
            g=originals[e]
            importance=2 if strategy!='geometry' and route_shape is not None and g.distance(route_shape)<.75 else 1 if strategy=='route_detour' and detour_shape is not None and g.distance(detour_shape)<.75 else 0
            return -importance,-len(original_meta['geometry'][e]),e
        for tolerance in [.05,.01,0.]:
            for eid in sorted(originals,key=entity_rank):
                old,quality=meta['geometry'][eid],meta['geometry_quality'][eid]
                meta['geometry'][eid]=originals[eid].simplify(tolerance,preserve_topology=True).wkb_hex if tolerance else original_meta['geometry'][eid]
                meta['geometry_quality'][eid]=f'simplify_{tolerance}_m' if tolerance else 'exact'
                candidate=encode(meta,free,selected,tile)
                if len(candidate)<=budget:data=candidate
                else:meta['geometry'][eid]=old;meta['geometry_quality'][eid]=quality
    _, recovered = decode(data)
    if np.any(recovered & ~free): raise AssertionError('Compression introduced false-free cells')
    return data, {'status': 'ok', 'bytes': len(data), 'budget': budget, 'full_bytes': len(full),
                  'ratio_actual': len(data)/len(full), 'retained_tiles': len(selected), 'strategy': strategy,
                  'semantic_geometry_approximation':meta.get('geometry_quality',{}),
                  'occupancy_conservative':True}


def load_grid(path):
    metadata, free = decode(Path(path).read_bytes())
    return Grid(tuple(metadata['origin']), metadata['resolution'], np.ones_like(free), ~free,
                metadata['floor'], metadata['z']), metadata


def _policy_components(meta, floors, indexed):
    """Construct a query-capable policy solely from budgeted serialized bytes."""
    from .bundle import MapBundle
    from .types import Entity,Floor,Connection,RobotProfile
    from .regions import RegionCompiler
    import shapely
    from shapely.geometry import box
    entities=[Entity(**e) for e in meta['catalog'].values()]
    bundle=MapBundle(np.empty((0,3)),np.empty((0,3),np.int32),np.empty(0,np.int32),entities,
                     floors,[Connection(**x) for x in meta.get('connections',[])],
                     {'source':'budgeted_policy_bytes_only','policy_payload_digest':digest(meta),
                      'source_map_hash':meta.get('source_map_hash')})
    profile=RobotProfile(**meta['profile'])
    class StoredGeometry:
        def __init__(self): self.footprints={}; self.evaluations=0
        def footprint(self,eid,mode='mesh'):
            if eid not in meta['geometry']: raise KeyError('Entity geometry absent from policy budget')
            shape=shapely.from_wkb(bytes.fromhex(meta['geometry'][eid]))
            return box(*shape.bounds) if mode=='bbox' else shape
    compiler=RegionCompiler(bundle,profile,indexed); compiler.geometry=StoredGeometry()
    return bundle,profile,compiler


def load_policy(path,indexed=False):
    """Only the supplied budgeted file is readable by this map constructor."""
    from .types import Floor
    grid,meta=load_grid(path)
    meta['loaded_grid_digest']=digest(grid.free.astype(int).tolist())
    bundle,profile,compiler=_policy_components(meta,[Floor(grid.floor,grid.z,[])],indexed)
    return bundle,grid,profile,compiler


def load_building_policy(path,indexed=False):
    from .types import Floor
    meta,grids=decode_building(Path(path).read_bytes())
    meta['loaded_grid_digest']=digest({k:g.free.astype(int).tolist() for k,g in grids.items()})
    bundle,profile,compiler=_policy_components(meta,[Floor(g.floor,g.z,[]) for g in grids.values()],indexed)
    return bundle,grids,profile,compiler


def static_route_priorities(grid,start_goal_pairs):
    """Counterfactual alternatives from static geometry, with no event-script input."""
    from .planning import astar
    from scipy.ndimage import binary_dilation
    route=set(); alternatives=set()
    for start,goal in start_goal_pairs:
        path=astar(grid.free,start,goal); route.update(path)
        if len(path)<6: continue
        for fraction in (.25,.5,.75):
            blocked=grid.free.copy(); p=path[int((len(path)-1)*fraction)]
            blocked[max(0,p[0]-1):p[0]+2,max(0,p[1]-1):p[1]+2]=False
            alternatives.update(astar(blocked,start,goal))
    def widen(cells):
        mask=np.zeros(grid.free.shape,bool)
        for p in cells: mask[p]=True
        return [tuple(map(int,rc)) for rc in np.argwhere(binary_dilation(mask,iterations=2) & grid.free)]
    return {'route':widen(route),'detour':widen(alternatives-route),'provenance':'static_map_counterfactual_routes_no_future_events'}


def compress_building(grids,metadata,ratio,strategy,priorities=None,tile=4):
    """One actual byte budget across ALL floors and shared required metadata."""
    if not 0<ratio<=1 or strategy not in {'geometry','route','route_detour'}: raise ValueError('Invalid budget/strategy')
    priorities=priorities or {}; keys=[]
    for floor,g in sorted(grids.items()):
        keys.extend((floor,r//tile,c//tile) for r in range(0,g.free.shape[0],tile) for c in range(0,g.free.shape[1],tile))
    def pack(selected):
        floors={}
        for floor,g in sorted(grids.items()):
            local={(r,c) for f,r,c in selected if f==floor}
            meta={'origin':g.origin,'resolution':g.resolution,'floor':floor,'z':g.z}
            floors[floor]=base64.b64encode(encode(meta,g.free,local,tile)).decode('ascii')
        payload={'metadata':metadata,'floors':floors}
        return b'MSB1'+zlib.compress(json.dumps(payload,separators=(',',':'),ensure_ascii=False).encode(),9)
    full=pack(set(keys)); budget=int(len(full)*ratio); data=pack(set())
    if len(data)>budget and metadata.get('geometry'):
        metadata=coarse_geometry(metadata);data=pack(set())
    if len(data)>budget: return None,{'status':'infeasible_metadata_budget','minimum':len(data),'budget':budget,'full_bytes':len(full)}
    if ratio==1.: return full,{'status':'ok','bytes':len(full),'budget':budget,'full_bytes':len(full),'floors':len(grids),'retained_tiles':len(keys)}
    priors={f:{kind:{(r//tile,c//tile) for r,c in p.get(kind,[])} for kind in ['route','detour']} for f,p in priorities.items()}
    def rank(key):
        floor,r,c=key; p=priors.get(floor,{})
        importance=3 if strategy!='geometry' and (r,c) in p.get('route',set()) else 2 if strategy=='route_detour' and (r,c) in p.get('detour',set()) else 0
        block=grids[floor].free[r*tile:(r+1)*tile,c*tile:(c+1)*tile]
        return -importance,-int(block.any() and not block.all()),key
    selected=set()
    for key in sorted(keys,key=rank):
        candidate=pack(selected|{key})
        if len(candidate)<=budget: data=candidate; selected.add(key)
    return data,{'status':'ok','bytes':len(data),'budget':budget,'full_bytes':len(full),'floors':len(grids),
                 'retained_tiles':len(selected),'strategy':strategy}


def decode_building(data):
    if data[:4]!=b'MSB1': raise ValueError('Unknown building policy schema')
    payload=json.loads(zlib.decompress(data[4:])); grids={}
    for floor,encoded in payload['floors'].items():
        meta,free=decode(base64.b64decode(encoded))
        grids[floor]=Grid(tuple(meta['origin']),meta['resolution'],np.ones_like(free),~free,floor,meta['z'])
    return payload['metadata'],grids
