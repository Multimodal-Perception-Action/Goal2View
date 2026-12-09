"""Shared, lossless query-cache improvements, not an index-only advantage.

Boolean masks are bit-packed; geometry uses unchanged WKB. One framed record is
encoded on insertion. Exact length bookkeeping replaces repeatedly serializing
the entire cache. No decoded mask or geometry is retained outside the budgeted
store. Runtime Python object overhead is reported via RSS, separately from wire
bytes. Data are encoded/decoded internally, never unpickled from external files.
"""
import pickle
import struct
import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry
from .query_cache import BoundedQueryCache, ComparisonCompiler, _SharedBudgetGeometry


class FramedQueryCache(BoundedQueryCache):
    MAGIC = b'MSNCACH2'
    HEADER = struct.Struct('<8s??QQQ')
    RECORD = struct.Struct('<QI')
    REVERSE = struct.Struct('<II')
    ID = struct.Struct('<Q')

    def __init__(self, budget_bytes, reverse_index=False, pack_masks=True, incremental=True):
        self.pack_masks = pack_masks
        self.incremental = incremental
        self.next_id = 0
        self.entry_bytes = self.reverse_bytes = 0
        super().__init__(budget_bytes, reverse_index)

    def encode_value(self, value):
        if isinstance(value, np.ndarray):
            if value.dtype == np.bool_ and self.pack_masks:
                return ('bits', value.shape, np.packbits(value.ravel(), bitorder='little').tobytes())
            return ('array', value.shape, value.dtype.str, value.tobytes(order='C'))
        if isinstance(value, BaseGeometry):
            return ('wkb', value.wkb)
        return ('object', value)

    def decode_value(self, payload):
        if payload[0] == 'bits':
            _, shape, bits = payload
            return np.unpackbits(np.frombuffer(bits, np.uint8), bitorder='little',
                                 count=int(np.prod(shape))).reshape(shape).astype(bool)
        if payload[0] == 'array':
            _, shape, dtype, values = payload
            return np.frombuffer(values, np.dtype(dtype)).reshape(shape).copy()
        if payload[0] == 'wkb':
            return shapely.from_wkb(payload[1])
        return payload[1]

    def get(self, key):
        if key not in self.entries:
            self.misses += 1
            return None
        self.hits += 1
        self.entries.move_to_end(key)
        # Each record is produced by put in this process. No public file loader.
        _, _, value = pickle.loads(self.entries[key]['record'])
        return self.decode_value(value)

    def put(self, key, value, entity_ids):
        if key in self.entries:
            self.drop(key)
        deps = tuple(sorted(set(entity_ids)))
        record = pickle.dumps((key, deps, self.encode_value(value)), protocol=5)
        self.entries[key] = {'id': self.next_id, 'record': record, 'dependencies': deps}
        self.next_id += 1
        self.entry_bytes += self.RECORD.size + len(record)
        if self.reverse_index:
            for entity in deps:
                if entity not in self.reverse:
                    self.reverse[entity] = set()
                    self.reverse_bytes += self.REVERSE.size + len(entity.encode('utf-8'))
                self.reverse[entity].add(key)
                self.reverse_bytes += self.ID.size
        while self.bytes() > self.budget:
            self.drop(next(iter(self.entries)))
            self.evictions += 1
        self.peak_bytes = max(self.peak_bytes, self.bytes())

    def drop(self, key):
        entry = self.entries.pop(key)
        self.entry_bytes -= self.RECORD.size + len(entry['record'])
        for entity in entry['dependencies']:
            if entity in self.reverse:
                self.reverse[entity].remove(key)
                self.reverse_bytes -= self.ID.size
                if not self.reverse[entity]:
                    del self.reverse[entity]
                    self.reverse_bytes -= self.REVERSE.size + len(entity.encode('utf-8'))

    def bytes(self):
        if not self.incremental:
            return len(self.serialize())
        return self.HEADER.size + self.entry_bytes + self.reverse_bytes

    def serialize(self):
        # Order encodes LRU. Reverse references point to IDs already in records;
        # no hidden key table, geometry cache, or decoded masks are serialized.
        chunks = [self.HEADER.pack(self.MAGIC, self.reverse_index, self.pack_masks,
                                  self.next_id, len(self.entries), len(self.reverse))]
        for entry in self.entries.values():
            chunks += [self.RECORD.pack(entry['id'], len(entry['record'])), entry['record']]
        for entity in sorted(self.reverse):
            encoded = entity.encode('utf-8')
            ids = sorted(self.entries[k]['id'] for k in self.reverse[entity])
            chunks += [self.REVERSE.pack(len(encoded), len(ids)), encoded]
            chunks += [self.ID.pack(i) for i in ids]
        return b''.join(chunks)

    def statistics(self):
        return dict(super().statistics(), wire_format='framed-v2', mask_bit_packing=self.pack_masks,
                    incremental_byte_accounting=self.incremental)


class OptimizedComparisonCompiler(ComparisonCompiler):
    def __init__(self, bundle, profile, strategy, budget_bytes, optimization='all'):
        if optimization not in {'all', 'accounting', 'packing'}:
            raise ValueError('Unknown shared optimization')
        super().__init__(bundle, profile, strategy, budget_bytes)
        self.store = FramedQueryCache(budget_bytes, strategy == 'dependency',
                                     pack_masks=optimization != 'accounting',
                                     incremental=optimization != 'packing')
        self.geometry = _SharedBudgetGeometry(bundle, self.store)
