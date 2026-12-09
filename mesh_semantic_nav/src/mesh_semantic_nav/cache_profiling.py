"""Exclusive nested wall-clock accounting for the CPU query comparison only.

Instrumentation is installed in one fresh worker process and is never imported
by navigation. Diagnostic reports are separate from uninstrumented timings.
"""
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
import time


class StageProfiler:
    def __init__(self):
        self.exclusive_ns = defaultdict(int)
        self.inclusive_ns = defaultdict(int)
        self.calls = defaultdict(int)
        self.stack = []
        self.active = False

    @contextmanager
    def span(self, name):
        if not self.active:
            yield
            return
        frame = [name, time.perf_counter_ns(), 0]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = time.perf_counter_ns() - frame[1]
            self.stack.pop()
            self.inclusive_ns[name] += elapsed
            self.exclusive_ns[name] += elapsed - frame[2]
            self.calls[name] += 1
            if self.stack:
                self.stack[-1][2] += elapsed

    def wrap(self, obj, name, stage):
        original = getattr(obj, name)

        @wraps(original)
        def measured(*args, **kwargs):
            with self.span(stage):
                return original(*args, **kwargs)
        setattr(obj, name, measured)

    def snapshot(self):
        return {k: {'exclusive_ms': self.exclusive_ns[k] / 1e6,
                    'inclusive_ms': self.inclusive_ns[k] / 1e6,
                    'calls': self.calls[k]} for k in sorted(self.calls)}

    def install(self, compiler):
        from . import query_cache
        self.wrap(compiler, 'key', 'key_build')
        self.wrap(compiler, 'primitive', 'semantic_predicates')
        self.wrap(compiler.geometry, 'footprint', 'geometry_dispatch')
        self.wrap(compiler.bundle, 'triangles_for', 'mesh_extract')
        self.wrap(query_cache, 'projected_union', 'geometry_projection')
        if hasattr(compiler.store, 'encode_value'):
            self.wrap(compiler.store, 'encode_value', 'cache_encode')
            self.wrap(compiler.store, 'decode_value', 'cache_decode')
        for name, stage in [('get', 'cache_lookup'), ('put', 'cache_insert_accounting'),
                            ('serialize', 'cache_serialization'), ('drop', 'cache_delete'),
                            ('invalidate', 'invalidation_scan')]:
            self.wrap(compiler.store, name, stage)


def difference(after, before):
    return {key: {field: value[field] - before.get(key, {}).get(field, 0)
                  for field in value} for key, value in after.items()}
