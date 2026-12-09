"""Use idle CPU capacity on later scenes. The original runner owns the per-scene locks."""
import concurrent.futures as cf
import os
import fcntl
import errno
import sys
from pathlib import Path
import subprocess
import time
from campaign import DATA, MAN, METHODS, ROOT, E


def help_lane(method, workers, middle=False):
    gate = ROOT / 'gates' / (method + '-pilot.json')
    assert gate.is_file()
    cpus = sorted(os.sched_getaffinity(0))
    def extra(args):
        index, ds, scene = args
        count = len(MAN[ds]['full'][scene])
        folder = ROOT / 'episodes' / method / ds / scene
        if folder.exists() and sum(1 for _ in folder.glob('*.json.gz')) >= count:
            return
        if middle:
            lock = ROOT / 'locks' / method / ds / (scene + '.lock')
            with lock.open('a') as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as error:
                    # CIFS may report EACCES for a non-blocking lock already held.
                    if error.errno in (errno.EAGAIN, errno.EACCES):
                        return
                    raise
        offset = (index * 5 + 2 * METHODS.index(method)) % len(cpus)
        affinity = ','.join(str(cpus[(offset + j) % len(cpus)]) for j in range(2))
        dest = ROOT / 'logs' / method / ds
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / (scene + '-extra.log')).open('a') as f:
            subprocess.run(['nice','-n','12','taskset','-c',affinity,'bash',
                            str(E/'mp3d-objectnav-transfer-v1/stage.sh'),str(ROOT/'run.py'),
                            ds, scene, 'full', method],stdout=f,stderr=f,check=True)
    queues = [list(reversed(sorted(MAN[d]['full']))) for d in DATA]
    jobs = []
    for i in range(max(map(len, queues))):
        for ds, queue in zip(DATA, queues):
            if i < len(queue):
                jobs.append((len(jobs), ds, queue[i]))
    if middle:
        rooms = sorted(MAN['hssd']['full'])
        ordered = sorted(range(len(rooms)), key=lambda i: abs(i - len(rooms)//2))
        jobs = [(i, 'hssd', rooms[i]) for i in ordered]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(extra, jobs))


if __name__ == '__main__':
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        middle = '--middle' in sys.argv
        counts = (3,3,3) if middle else (3,5,2)
        work = [pool.submit(help_lane, m, w, middle) for m, w in zip(METHODS, counts)]
        for item in work:
            item.result()
