"""Detached per-lane supervisor. Both frozen pilot splits must pass before full."""
import concurrent.futures
import fcntl
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = ('hssd', 'mp3d')


def run(lane, workers):
    out = HERE / lane
    logs = out / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    lock = (out / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifests = {ds: json.loads((HERE.parent / 'known-mesh-external-v1' /
                 ('freeze-' + ds + '.json')).read_bytes()) for ds in DATASETS}
    assert [sum(map(len, manifests[d]['full'].values())) for d in DATASETS] == [1248,2195]
    stage = HERE.parent / 'mp3d-objectnav-transfer-v1' / 'stage.sh'
    for phase in ('pilot', 'full'):
        def execute(job):
            ds, scene = job
            ids = manifests[ds][phase][scene]
            path = logs / (phase + '-' + ds + '-' + scene + '.log')
            with path.open('a') as log:
                jobcmd = ['bash', str(stage), str(HERE / (lane + '.py')), ds, scene, phase]
                proc = subprocess.run(jobcmd, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError((lane, phase, ds, scene, proc.returncode, str(path)))
            for item in ids:
                assert (out / 'episodes' / ds / scene / (item + '.json.gz')).stat().st_size
            print(phase, ds, scene, len(ids), flush=True)
        by_dataset = [[(ds, scene) for scene, ids in manifests[ds][phase].items() if ids]
                      for ds in DATASETS]
        work = [x for pair in itertools.zip_longest(*by_dataset) for x in pair if x]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(execute, work))
        counts = {d:sum(map(len,manifests[d][phase].values())) for d in DATASETS}
        assert list(counts.values()) == ([12,12] if phase == 'pilot' else [1248,2195])
        (out / (phase + '-passed.json')).write_text(json.dumps(counts))
    print('finished', lane, flush=True)


if __name__=='__main__':
    run(sys.argv[1], int(sys.argv[2]))
