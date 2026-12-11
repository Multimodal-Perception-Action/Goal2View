"""Grounded region algebra, with identical indexed and on-demand semantics."""
from dataclasses import asdict
import time
import math
import json
from pathlib import Path
import numpy as np
import shapely
from scipy.ndimage import label
from .geometry import GeometryStore
from .types import GoalRegion, Grid, digest


RELATIONS = {'near', 'front', 'behind', 'left', 'right', 'between', 'end_near', 'and'}
REGION_PROTOCOL_VERSION = 2  # Ground service goals exclude the anchor's footprint.


class UnresolvedReference(ValueError):
    """A valid relation lacks a known referential frame, requiring clarification."""


def dependencies(expr):
    result = set(expr.get('anchors', []))
    for child in expr.get('children', []): result |= dependencies(child)
    return result


def validate_expression(expr, bundle):
    if not isinstance(expr, dict) or expr.get('op') not in RELATIONS: raise ValueError('Unknown relation')
    op = expr['op']
    allowed = {'op', 'anchors', 'children', 'distance', 'width', 'frame', 'yaw', 'floor'}
    if set(expr) - allowed: raise ValueError('Unexpected expression fields')
    if op == 'and':
        if len(expr.get('children', [])) < 2: raise ValueError('and needs at least two children')
        for c in expr['children']: validate_expression(c, bundle)
    else:
        n = 2 if op in {'between', 'end_near'} else 1
        if len(expr.get('anchors', [])) != n: raise ValueError('Wrong anchor count')
        for eid in expr['anchors']: bundle.entity(eid)
        if len(set(expr['anchors'])) != n: raise ValueError('Repeated anchors')
        if op in {'front', 'behind', 'left', 'right'}:
            if expr.get('frame') not in {'world', 'object', 'start_view'}: raise ValueError('Explicit frame required')
            if expr['frame'] == 'object' and bundle.entity(expr['anchors'][0]).yaw is None:
                raise UnresolvedReference('Object front is unknown; clarification required')
            if expr['frame'] == 'start_view' and not isinstance(expr.get('yaw'), (int, float)):
                raise ValueError('Frozen start-view yaw required')
            if 'yaw' in expr and (not isinstance(expr['yaw'],(int,float)) or not math.isfinite(expr['yaw'])):
                raise ValueError('Invalid reference-frame yaw')
            if expr['frame']=='world' and expr.get('yaw',0.)!=0.:
                raise ValueError('World reference yaw must be zero')
        # Numeric relation parameters are protocol defaults, shown in the parse prompt.
        for key in ('distance', 'width'):
            if key in expr and (not isinstance(expr[key], (int, float)) or not 0 < expr[key] <= 100):
                raise ValueError('Invalid relation distance')
    floors = {bundle.entity(e).floor for e in dependencies(expr)}
    if len(floors) > 1: raise ValueError('Cross-floor spatial relation requires an explicit separate goal')
    if expr.get('floor') is not None and expr['floor'] not in {f.id for f in bundle.floors}:
        raise ValueError('Unknown floor')
    if expr.get('floor') is not None and floors and expr['floor'] not in floors:
        raise ValueError('Requested floor conflicts with anchor floor')


class RegionCompiler:
    def __init__(self, bundle, profile, indexed=False, geometry_mode='mesh', cache_policy=None):
        self.bundle, self.profile = bundle, profile
        self.cache_policy=cache_policy or ('primitive' if indexed else 'none')
        if self.cache_policy not in {'none','region','primitive'}:raise ValueError('Unknown cache policy')
        self.indexed, self.geometry_mode = self.cache_policy=='primitive', geometry_mode
        self.geometry = GeometryStore(bundle)
        # Stable within one loaded map lineage. revise_entity increments the
        # affected entity version; unrelated entities retain reusable primitives.
        # Loading another map creates a new compiler/namespace. Connectivity is
        # still recomputed from the current grid on every compile.
        self.map_namespace=bundle.fingerprint
        self.cache = {}; self.reverse = {}; self.hits = self.misses = self.invalidations = 0
        self.timings = []
        self.stage_timings=[]
        self.active_intent=None;self.active_floor=None;self.continuous_checks=0

    def contains_pose(self,pose):
        """Check actual estimated XY against the relation, not its cell centre.

        A tiny one-point query reuses geometry but is never inserted into the
        persistent region cache. Invoked only when the raster goal is a candidate.
        """
        if self.active_intent is None:return False
        epsilon=1e-8
        probe=Grid((float(pose[0])-epsilon/2,float(pose[1])-epsilon/2),epsilon,
            np.ones((1,1),bool),np.zeros((1,1),bool),self.active_floor)
        old_indexed,old_hits,old_misses=self.indexed,self.hits,self.misses
        try:
            self.indexed=False;self.continuous_checks+=1
            return bool(self.primitive(self.active_intent.expression,probe)[0,0])
        finally:self.indexed,self.hits,self.misses=old_indexed,old_hits,old_misses

    def key(self, expr, grid):
        return digest({'protocol':REGION_PROTOCOL_VERSION,'expression': expr, 'entities': [asdict(self.bundle.entity(x)) for x in sorted(dependencies(expr))],
                       'map': self.map_namespace, 'robot': self.profile.fingerprint,
                       'budgeted_payload':self.bundle.metadata.get('policy_payload_digest'),
                       'grid': [grid.origin, grid.resolution, grid.supported.shape, grid.floor], 'mode': self.geometry_mode})

    def primitive(self, expr, grid):
        key = self.key(expr, grid) if self.indexed else None
        if self.indexed and key in self.cache:
            self.hits += 1; return self.cache[key].copy()
        self.misses += 1
        if expr['op'] == 'and':
            mask = np.logical_and.reduce([self.primitive(c, grid) for c in expr['children']])
        else:
            shape = self.geometry.footprint(expr['anchors'][0], self.geometry_mode)
            x, y = grid.centers(); pts = shapely.points(x, y)
            distance = float(expr.get('distance', .75))
            op = expr['op']
            mask = (shapely.distance(pts, shape) <= distance) & ~shapely.intersects(shape,pts)
            center = np.array([shape.centroid.x, shape.centroid.y])
            if op in {'front', 'behind', 'left', 'right'}:
                frame = expr['frame']
                yaw = self.bundle.entity(expr['anchors'][0]).yaw if frame == 'object' else expr.get('yaw', 0.)
                direction = np.array([np.cos(yaw), np.sin(yaw)])
                if op == 'behind': direction *= -1
                if op in {'left', 'right'}:
                    direction = np.array([-direction[1], direction[0]]) * (1 if op == 'left' else -1)
                # Whole candidate cell must be on the specified side of the centroid.
                mask &= (x-center[0])*direction[0] + (y-center[1])*direction[1] >= grid.resolution/2
            elif op == 'between':
                other = self.geometry.footprint(expr['anchors'][1], self.geometry_mode)
                segment = shapely.shortest_line(shape, other)
                if segment.length < 1e-8: mask[:] = False
                else:
                    ab = np.asarray(segment.coords); vector = ab[1]-ab[0]
                    t = ((x-ab[0, 0])*vector[0] + (y-ab[0, 1])*vector[1]) / (vector @ vector)
                    mask = (t >= 0) & (t <= 1) & (shapely.distance(pts, segment) <= expr.get('width', .5)/2)
                    mask &= ~shapely.intersects(shape, pts) & ~shapely.intersects(other, pts)
            elif op == 'end_near':
                other = self.geometry.footprint(expr['anchors'][1], self.geometry_mode)
                rect = np.asarray(shape.minimum_rotated_rectangle.exterior.coords)[:4]
                lengths = np.linalg.norm(np.roll(rect, -1, axis=0)-rect, axis=1)
                axis = rect[(np.argmax(lengths)+1)%4]-rect[np.argmax(lengths)]
                axis /= np.linalg.norm(axis)
                toward = np.array([other.centroid.x, other.centroid.y])-center
                if abs(toward @ axis) < 1e-6: raise ValueError('Reference does not distinguish either end')
                axis *= np.sign(toward @ axis)
                bound = max((rect-center) @ axis)
                mask &= (x-center[0])*axis[0] + (y-center[1])*axis[1] >= bound - expr.get('width', .3)
        if self.indexed:
            self.cache[key] = mask.copy()
            for entity in dependencies(expr): self.reverse.setdefault(entity, set()).add(key)
        return mask

    def invalidate(self, entity_ids):
        keys = set().union(*(self.reverse.get(e, set()) for e in entity_ids)) if entity_ids else set()
        for k in keys: self.cache.pop(k, None)
        for values in self.reverse.values():values.difference_update(keys)
        for key in list(self.geometry.footprints):
            if key[0] in entity_ids: self.geometry.footprints.pop(key)
        self.invalidations += len(keys)
        return len(keys)

    def compile(self, intent, grid, start):
        if intent.status != 'resolved': raise ValueError('Cannot ground unresolved intent')
        validate_expression(intent.expression, self.bundle)
        self.active_intent=intent;self.active_floor=grid.floor
        t = time.perf_counter()
        if self.cache_policy=='none':
            # Ordinary geometry caching is allowed in BOTH strong baselines.
            self.cache.clear()
        if self.cache_policy=='region':
            # Strong ordinary baseline: cache the ENTIRE expression, using the
            # same entity/robot/frame versions and explicit invalidation as the
            # primitive index. Never cache dynamic standability/reachability.
            key=self.key(intent.expression,grid)
            if key in self.cache:
                self.hits+=1;semantic=self.cache[key].copy()
            else:
                semantic=self.primitive(intent.expression,grid)
                self.cache[key]=semantic.copy()
                for entity in dependencies(intent.expression):self.reverse.setdefault(entity,set()).add(key)
        else:semantic = self.primitive(intent.expression, grid)
        semantic_ms=(time.perf_counter()-t)*1000
        t_standable=time.perf_counter()
        desired_floor = intent.expression.get('floor')
        anchor_floors = {self.bundle.entity(e).floor for e in dependencies(intent.expression)}
        if (desired_floor and desired_floor != grid.floor) or (anchor_floors and grid.floor not in anchor_floors):
            semantic[:] = False
        standable = semantic & grid.free
        standable_ms=(time.perf_counter()-t_standable)*1000
        t_connectivity=time.perf_counter()
        # Recompute global connectivity after every observed grid update. No stale
        # reachable mask in the local dependency cache.
        labels, _ = label(grid.free)
        r, c = start
        reachable = np.zeros_like(semantic)
        if 0 <= r < labels.shape[0] and 0 <= c < labels.shape[1] and labels[r, c]:
            reachable = standable & (labels == labels[r, c])
        status = 'valid' if reachable.any() else 'no_known_route' if standable.any() else 'no_safe_stance' if semantic.any() else 'empty_semantic'
        total_ms=(time.perf_counter()-t)*1000
        self.timings.append(total_ms)
        self.stage_timings.append({'semantic_ms':semantic_ms,'standable_ms':standable_ms,
            'connectivity_ms':(time.perf_counter()-t_connectivity)*1000,'total_ms':total_ms})
        return GoalRegion(semantic, standable, reachable, grid.floor,
                          digest([self.key(intent.expression, grid), grid.version]),
                          dependencies(intent.expression), status)

    @property
    def cache_bytes(self): return sum(x.nbytes for x in self.cache.values())

    def statistics(self):
        return {'cache_policy':self.cache_policy,'cache_hits':self.hits,'primitive_evaluations':self.misses,
                'invalidated_entries':self.invalidations,'cached_masks':len(self.cache),'mask_payload_bytes':self.cache_bytes,
                'geometry_evaluations':self.geometry.evaluations,
                'geometry_wkb_bytes':sum(len(g.wkb) for g in self.geometry.footprints.values()),
                'compile_calls':len(self.timings),'continuous_checks':self.continuous_checks,
                'stage_total_ms':{k:sum(x[k] for x in self.stage_timings) for k in ['semantic_ms','standable_ms','connectivity_ms','total_ms']}}

    def save_index(self,directory):
        if not self.indexed: raise ValueError('Only indexed mode has a persistent primitive index')
        from .bundle import file_hash
        p=Path(directory); p.mkdir(parents=True,exist_ok=False)
        keys=sorted(self.cache)
        np.savez_compressed(p/'primitives.npz',**{f'm{i}':self.cache[key] for i,key in enumerate(keys)})
        metadata={'schema':1,'protocol':REGION_PROTOCOL_VERSION,'map_hash':self.bundle.fingerprint,'robot_hash':self.profile.fingerprint,
                  'mode':self.geometry_mode,'keys':keys,'reverse':{k:sorted(v) for k,v in self.reverse.items()},
                  'array_hash':file_hash(p/'primitives.npz'),'reachable_masks_persisted':False}
        (p/'index.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        return sum(f.stat().st_size for f in p.iterdir())

    def load_index(self,directory):
        from .bundle import file_hash
        p=Path(directory); meta=json.loads((p/'index.json').read_text(encoding='utf-8'))
        if meta.get('protocol')!=REGION_PROTOCOL_VERSION or meta['map_hash']!=self.bundle.fingerprint or meta['robot_hash']!=self.profile.fingerprint or meta['mode']!=self.geometry_mode:
            raise ValueError('Index map/robot/mode versions differ')
        if meta['array_hash']!=file_hash(p/'primitives.npz'): raise ValueError('Index checksum failed')
        with np.load(p/'primitives.npz',allow_pickle=False) as arrays:
            self.cache={key:arrays[f'm{i}'].copy() for i,key in enumerate(meta['keys'])}
        self.reverse={k:set(v) for k,v in meta['reverse'].items()}
        self.indexed=True


class CoordinateCompiler:
    """Coordinate-only control diagnostic, explicitly distinct from semantic success."""
    def __init__(self,target,tolerance=.12): self.target=np.asarray(target); self.tolerance=tolerance
    def contains_pose(self,pose): return bool(np.linalg.norm(np.asarray(pose)[:2]-self.target)<=self.tolerance)
    def invalidate(self,entities): return 0
    def compile(self,intent,grid,start):
        x,y=grid.centers(); semantic=(x-self.target[0])**2+(y-self.target[1])**2<=self.tolerance**2
        standable=semantic & grid.free; labels,_=label(grid.free); reachable=np.zeros_like(semantic)
        r,c=start
        if 0<=r<labels.shape[0] and 0<=c<labels.shape[1] and labels[r,c]: reachable=standable & (labels==labels[r,c])
        status='valid' if reachable.any() else 'no_known_route'
        return GoalRegion(semantic,standable,reachable,grid.floor,str(grid.version),set(),status)
