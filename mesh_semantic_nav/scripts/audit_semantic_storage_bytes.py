"""Read existing MSN1 policy bytes; write a separate storage-accounting audit.

Zlib encodes the entire JSON as one stream. Component compressed costs are not
uniquely separable. We therefore report actual total, exact raw JSON counts,
two explicit telescoping attribution orders, and omission marginals. These
counterfactual recompressions are accounting diagnostics, not new policies.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from mesh_semantic_nav.compression import coarse_geometry, decode, encode


def raw(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=False).encode()


def split_payload(payload):
    meta = payload['metadata']
    return {
        'metadata': {k: v for k, v in meta.items() if k not in {'geometry', 'geometry_quality'}},
        'semantic_footprints': {k: v for k, v in meta.items() if k in {'geometry', 'geometry_quality'}},
        'grid_header': {'shape': payload['shape'], 'tile': payload['tile']},
        'coarse_occupancy': payload['coarse'],
        'detailed_tiles': payload['details'],
    }


def subset(payload, chosen):
    # Preserve the exact ordering used by the real encoder when all are chosen.
    answer = {}
    if 'metadata' in chosen or 'semantic_footprints' in chosen:
        answer['metadata'] = {
            k: v for k, v in payload['metadata'].items()
            if ('semantic_footprints' if k in {'geometry', 'geometry_quality'} else 'metadata') in chosen
        }
    if 'grid_header' in chosen:
        answer['shape'] = payload['shape']; answer['tile'] = payload['tile']
    if 'coarse_occupancy' in chosen: answer['coarse'] = payload['coarse']
    if 'detailed_tiles' in chosen: answer['details'] = payload['details']
    return answer


def compressed_size(payload):
    return 4 + len(zlib.compress(raw(payload), 9))


def attribution(payload, order):
    previous = compressed_size({}); chosen = set(); deltas = {}
    for group in order:
        chosen.add(group)
        current = compressed_size(subset(payload, chosen))
        deltas[group] = current - previous
        previous = current
    return {'order': order, 'magic_bytes': 4, 'empty_json_zlib_bytes': compressed_size({}) - 4,
            'marginal_compressed_bytes': deltas, 'sum_bytes': previous}


def analyze_file(path):
    data = path.read_bytes(); plain = zlib.decompress(data[4:]); payload = json.loads(plain)
    assert raw(payload) == plain, path
    assert compressed_size(payload) == len(data), path
    groups = split_payload(payload)
    raw_fields = {k: len(raw(v)) for k, v in groups.items()}
    details = payload['details']
    # Coordinates / dimensions are record addressing, not a query dependency index.
    raw_fields['detail_address_values_only'] = sum(len(raw(x[:4])) for x in details)
    raw_fields['detail_packed_values_only'] = sum(len(raw(x[4])) for x in details)
    group_names = list(groups)
    return {
        'file': str(path), 'sha256': hashlib.sha256(data).hexdigest(),
        'actual_serialized_bytes': len(data), 'uncompressed_json_bytes': len(plain),
        'raw_value_bytes_not_additive': raw_fields,
        'raw_metadata_fields': {k: len(raw(v)) for k, v in payload['metadata'].items()},
        'catalog_field_raw_bytes': {
            key: sum(len(raw(entity.get(key))) for entity in payload['metadata']['catalog'].values())
            for key in next(iter(payload['metadata']['catalog'].values()))
        },
        'standalone_dependency_index_bytes': 0,
        'detail_record_count': len(details),
        'detail_packed_binary_bytes_before_json': sum(len(x[4]) for x in details),
        'coarse_binary_bytes_before_json': len(payload['coarse']),
        'actual_omit_marginal_bytes': {
            group: len(data) - compressed_size(subset(payload, set(group_names) - {group}))
            for group in group_names
        },
        'attribution_geometry_last': attribution(payload,
            ['metadata', 'grid_header', 'coarse_occupancy', 'detailed_tiles', 'semantic_footprints']),
        'attribution_geometry_first': attribution(payload,
            ['metadata', 'semantic_footprints', 'grid_header', 'coarse_occupancy', 'detailed_tiles']),
    }


def analyze_scene(root, name):
    run = root / f'artifacts/semantic-storage-{name}-v2-20261113'
    results = json.loads((run / 'results.json').read_text())
    files = sorted((run / 'policies').glob('*.bin'))
    full = (run / 'policies/geometry-1.bin').read_bytes()
    meta, free = decode(full)
    payload = json.loads(zlib.decompress(full[4:])); tile = payload['tile']
    all_tiles = {(r // tile, c // tile) for r in range(0, free.shape[0], tile)
                 for c in range(0, free.shape[1], tile)}
    mixed, full_free, full_blocked = set(), set(), set()
    for rc in all_tiles:
        r, c = rc; block = free[r*tile:(r+1)*tile, c*tile:(c+1)*tile]
        (full_free if block.all() else mixed if block.any() else full_blocked).add(rc)
    bbox = coarse_geometry(meta)
    sizes = {
        'exact_geometry_no_details': len(encode(meta, free, set(), tile)),
        'exact_geometry_all_details': len(encode(meta, free, all_tiles, tile)),
        'bbox_geometry_no_details': len(encode(bbox, free, set(), tile)),
        'bbox_geometry_all_details': len(encode(bbox, free, all_tiles, tile)),
        'bbox_geometry_mixed_details_only': len(encode(bbox, free, mixed, tile)),
    }
    assert sizes['exact_geometry_all_details'] == len(full)
    _, mixed_free = decode(encode(bbox, free, mixed, tile))
    assert np.array_equal(mixed_free, free)
    config_diagnostics = []
    for config in results['compressions']:
        config_diagnostics.append({
            'strategy': config['strategy'], 'ratio': config['ratio'], 'status': config['status'],
            'budget': config['budget'], 'retained_tiles': config.get('retained_tiles'),
            'actual_bytes': config.get('bytes'),
            'exact_no_details_fit': sizes['exact_geometry_no_details'] <= config['budget'],
            'bbox_all_details_fit': sizes['bbox_geometry_all_details'] <= config['budget'],
            'bbox_no_details_fit': sizes['bbox_geometry_no_details'] <= config['budget'],
            'budget_minus_bbox_all_details': config['budget'] - sizes['bbox_geometry_all_details'],
        })
    priorities = json.loads((run / 'static-priorities.json').read_text())
    by_method = {method: [(run / f'policies/{method}-{ratio:g}.bin').read_bytes()
                         if (run / f'policies/{method}-{ratio:g}.bin').exists() else None
                         for ratio in [1., .5, .25, .125]]
                 for method in ['geometry', 'route', 'connectivity', 'route_detour']}
    comparisons = []
    for i, ratio in enumerate([1., .5, .25, .125]):
        for method in ['geometry', 'connectivity', 'route_detour']:
            one, two = by_method['route'][i], by_method[method][i]
            if one is None or two is None: continue
            m1, f1 = decode(one); m2, f2 = decode(two)
            comparisons.append({'ratio': ratio, 'ordinary_route_vs': method,
                'whole_file_identical': one == two, 'free_grid_identical': np.array_equal(f1, f2),
                'semantic_geometry_identical': m1['geometry'] == m2['geometry'],
                'geometry_quality_identical': m1.get('geometry_quality') == m2.get('geometry_quality'),
                'different_geometry_entities': [eid for eid in m1['geometry']
                    if m1['geometry'][eid] != m2['geometry'].get(eid)]})
    conn = priorities['connectivity']
    return {'scene': name, 'full_bytes': len(full), 'shape': list(free.shape),
        'grid_free_cells': int(free.sum()), 'tile_count': len(all_tiles),
        'mixed_tile_count': len(mixed), 'all_free_tile_count': len(full_free),
        'all_blocked_tile_count': len(full_blocked), 'codec_counterfactual_bytes': sizes,
        'bbox_detail_marginal_bytes': sizes['bbox_geometry_all_details'] - sizes['bbox_geometry_no_details'],
        'configurations': config_diagnostics, 'policy_comparisons': comparisons,
        'connectivity_prior': {k: conn[k] for k in ['primary_tiles', 'secondary_tiles', 'nodes', 'edges',
            'articulation_nodes', 'bridge_edges', 'terminal_nodes']},
        'files': [analyze_file(path) for path in files]}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True); args = parser.parse_args()
    root = Path(args.root); out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    scenes = {name: analyze_scene(root, name) for name in ['scene1', 'scene2', 'scene3']}
    report = {'kind': 'read_only_posthoc_serialized_byte_audit', 'scenes': scenes,
        'old_results_modified': False, 'physical_experiments': 0, 'api_calls': 0,
        'compressed_attribution_warning': 'One global zlib stream: component costs are non-unique. '
            'Reported telescoping recompressions sum to the real file size but depend on declared order; '
            'omission marginals and raw-value counts are not additive.',
        'counterfactual_warning': 'Recompression measures storage allocation only, not new policy performance.'}
    (out / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(out), 'files': sum(len(s['files']) for s in scenes.values()),
                      'scenes': {name: s['codec_counterfactual_bytes'] for name, s in scenes.items()}}))


if __name__ == '__main__': main()
