"""Three bounded caches over the SAME RegionCompiler geometric operations.

whole: cache complete expressions; memo: cache subexpressions, selectively scan
dependency metadata on revision; dependency: same reuse, reverse-index invalidation.
All include geometry, masks, keys, dependency metadata and LRU order in the same
actual uncompressed serialized-byte cap. Serialization/eviction is timed work.
"""
from collections import OrderedDict
import pickle
import numpy as np
from shapely.geometry import box
from .geometry import projected_union
from .regions import RegionCompiler,dependencies


class BoundedQueryCache:
    def __init__(self,budget_bytes,reverse_index=False):
        self.budget=int(budget_bytes);self.reverse_index=reverse_index
        self.entries=OrderedDict();self.reverse={}
        self.hits=self.misses=self.evictions=self.invalidations=self.entries_examined=0
        self.peak_bytes=0
        if self.bytes()>self.budget:raise ValueError('Budget cannot hold empty cache metadata')

    def serialize(self):
        return pickle.dumps({'entries':list(self.entries.items()),'reverse':self.reverse,
                             'reverse_index':self.reverse_index},protocol=5)

    def bytes(self):return len(self.serialize())

    def get(self,key):
        if key not in self.entries:self.misses+=1;return None
        self.hits+=1;self.entries.move_to_end(key)
        return self.entries[key]['value']

    def drop(self,key):
        entry=self.entries.pop(key)
        for entity in entry['dependencies']:
            if entity in self.reverse:
                self.reverse[entity].discard(key)
                if not self.reverse[entity]:del self.reverse[entity]

    def put(self,key,value,entity_ids):
        if key in self.entries:self.drop(key)
        deps=tuple(sorted(set(entity_ids)))
        self.entries[key]={'value':value.copy() if isinstance(value,np.ndarray) else value,'dependencies':deps}
        if self.reverse_index:
            for entity in deps:self.reverse.setdefault(entity,set()).add(key)
        while self.bytes()>self.budget:
            self.drop(next(iter(self.entries)));self.evictions+=1
        self.peak_bytes=max(self.peak_bytes,self.bytes())

    def invalidate(self,entity_ids):
        ids=set(entity_ids)
        if not ids:return 0
        if self.reverse_index:
            affected=set().union(*(self.reverse.get(e,set()) for e in ids))
            self.entries_examined+=len(affected)
        else:
            self.entries_examined+=len(self.entries)
            affected={k for k,v in self.entries.items() if ids.intersection(v['dependencies'])}
        for key in sorted(affected,key=repr):self.drop(key)
        self.invalidations+=len(affected)
        return len(affected)

    def statistics(self):
        return {'serialized_bytes':self.bytes(),'peak_serialized_bytes':self.peak_bytes,'budget_bytes':self.budget,
                'entries':len(self.entries),'hits':self.hits,'misses':self.misses,'evictions':self.evictions,
                'invalidated_entries':self.invalidations,'invalidation_entries_examined':self.entries_examined}


class _SharedBudgetGeometry:
    def __init__(self,bundle,store):self.bundle=bundle;self.store=store;self.evaluations=0
    def footprint(self,eid,mode='mesh'):
        key=('geometry',eid,self.bundle.entity(eid).version,mode)
        result=self.store.get(key)
        if result is None:
            triangles=self.bundle.triangles_for(eid)
            if not len(triangles):raise ValueError('Entity has no geometry')
            if mode=='bbox':
                lo,hi=triangles.reshape(-1,3).min(0),triangles.reshape(-1,3).max(0);result=box(lo[0],lo[1],hi[0],hi[1])
            else:result=projected_union(triangles)
            self.evaluations+=1;self.store.put(key,result,[eid])
        return result


class ComparisonCompiler(RegionCompiler):
    def __init__(self,bundle,profile,strategy,budget_bytes):
        if strategy not in {'whole','memo','dependency'}:raise ValueError('Unknown comparison method')
        super().__init__(bundle,profile,cache_policy='primitive')
        self.strategy=strategy;self.store=BoundedQueryCache(budget_bytes,strategy=='dependency')
        self.geometry=_SharedBudgetGeometry(bundle,self.store)
        self.indexed=False  # shared parent evaluates primitives, not its unbounded cache
        self._depth=0;self._cache_enabled=True

    def primitive(self,expr,grid):
        cacheable=self._cache_enabled and (self.strategy!='whole' or self._depth==0)
        key=('semantic',self.key(expr,grid)) if cacheable else None
        if cacheable:
            found=self.store.get(key)
            if found is not None:self.hits+=1;return found.copy()
        self._depth+=1
        try:value=super().primitive(expr,grid)
        finally:self._depth-=1
        if cacheable:self.store.put(key,value,dependencies(expr))
        return value

    def contains_pose(self,pose):
        self._cache_enabled=False
        try:return super().contains_pose(pose)
        finally:self._cache_enabled=True

    def invalidate(self,entities):return self.store.invalidate(entities)

    def statistics(self):
        return dict(self.store.statistics(),strategy=self.strategy,semantic_cache_hits=self.hits,
                    expression_evaluations=self.misses,geometry_evaluations=self.geometry.evaluations,
                    compile_calls=len(self.timings))
