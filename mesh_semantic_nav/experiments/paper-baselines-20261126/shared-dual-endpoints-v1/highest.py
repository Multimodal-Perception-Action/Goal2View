"""Execute the frozen best category policy and its matched external planner afresh."""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pool-planner-cross-v1'))
import route_run as original
from common import manifest, result as archive_result


def destination(lane, ds, key):
    return HERE / 'highest' / 'episodes' / ds / (key + '.json.gz')


def run(ds, scene, phase):
    original.result = destination
    original.run(ds, scene, phase)
    for episode in manifest(ds)[phase][scene]:
        key = scene + '/' + episode
        with gzip.open(destination('route', ds, key)) as stream:
            row = json.load(stream)
        with gzip.open(archive_result('route', ds, key)) as stream:
            prior = json.load(stream)
        for field in ('key', 'category', 'count', 'candidate_digest', 'start', 'initial'):
            assert row[field] == prior[field], (key, field)
        assert set(row['methods']) == {'detour', 'hov'}


if __name__ == '__main__':
    run(*sys.argv[1:])
