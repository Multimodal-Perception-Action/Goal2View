"""Keep the publisher's visual feature cache but patchify only frames absent from it."""
from contextlib import contextmanager
import inspect
import os
import textwrap
import weakref
from unittest.mock import patch
import torch

def pixel_misses(cache, frames, config):
    from stopwatch.model.qwen import patchify_images
    missing = [i for i, frame in enumerate(frames)
               if id(frame) not in cache.entries or cache.entries[id(frame)][0]() is not frame]
    # Rollout appends a new, detached frame to each active slot on every action.
    if len(missing) != 1:
        raise ValueError(("single active slot must append exactly one new frame", missing))
    pixels, one_grid = patchify_images(frames[missing[0]].unsqueeze(0), config)
    return pixels, one_grid.expand(len(frames), -1).clone(), missing

@contextmanager
def ordered_features(cache, backbone, frames, missing):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures
    original = backbone.get_image_features
    def features(pixel_values, image_grid_thw=None, **kwargs):
        output = original(pixel_values, image_grid_thw[missing], **kwargs)
        for j, i in enumerate(missing):
            cache.entries[id(frames[i])] = (
                weakref.ref(frames[i]), output.pooler_output[j].detach().clone(),
                tuple(part[j].detach().clone() for part in output.deepstack_features))
        ordered = [cache.entries[id(frame)] for frame in frames]
        assert all(entry[0]() is frame for entry, frame in zip(ordered, frames))
        return BaseModelOutputWithDeepstackFeatures(
            pooler_output=tuple(entry[1] for entry in ordered),
            deepstack_features=[tuple(entry[2][i] for entry in ordered) for i in range(len(ordered[0][2]))])
    with patch.object(backbone, 'get_image_features', features):
        yield

def install():
    from stopwatch.model.rollout import Rollout
    original = Rollout._perception
    src = textwrap.dedent(inspect.getsource(original))
    changes = {
        'pixels, grid = patchify_images(torch.stack(frames), self.model.config)':
        'pixels, grid, missing = pixel_misses(self._vision, frames, self.model.config)',
        'self._vision.use(backbone, frames)': 'ordered_features(self._vision, backbone, frames, missing)'}
    if os.environ.get('STOP_DIRECT_CACHE') == '1':
        changes.update({
            'packed = min(lengths) != max(lengths)': 'packed = min(lengths) != max(lengths)\n    cache = prefill_store(self, lengths)',
            'image_grid_thw=grid, use_cache=True, return_dict=True)': 'image_grid_thw=grid, past_key_values=cache, use_cache=True, return_dict=True)',
            'self._prepare_window(output.past_key_values, lengths, offsets if packed else None)': 'finish_store(self, lengths)'})
    for old, new in changes.items():
        if src.count(old) != 1:
            raise RuntimeError('Unexpected publisher implementation: ' + old)
        src = src.replace(old, new)
    ns = dict(original.__globals__, pixel_misses=pixel_misses, ordered_features=ordered_features,
              prefill_store=prefill_store, finish_store=finish_store)
    exec(compile(src, '<single-slot-cached-perception>', 'exec'), ns)
    Rollout._perception = ns['_perception']

def prefill_store(rollout, lengths):
    """Write the same prefill K/V into the released single-slot decode allocation."""
    from stopwatch.model.rollout import Cache, _RowWrite, _Store
    if len(lengths) != 1:
        raise ValueError('Direct prefill supports one active slot')
    capacity = ((lengths[0] + rollout.max_new_tokens + len(rollout.trie.cue_ids) + 4 + 1023) // 1024) * 1024
    store = rollout._window_store
    if store is None or store.capacity < capacity:
        rollout._window_graph = None
        store = rollout._window_store = _Store(1, capacity, len(rollout.language.layers))
    store.lengths[0] = 0
    return Cache(layers=[_RowWrite(store, i, 0) for i in range(store.num_layers)])

def finish_store(rollout, lengths):
    from stopwatch.model.rollout import _capture_decode
    store = rollout._window_store
    store.lengths[:] = lengths
    store.sync()
    if rollout._window_graph is None:
        rollout._window_graph = _capture_decode(rollout.model.qwen.model, rollout.language, store)
    return store, rollout._window_graph

