"""Start MP3D scene workers as soon as each paired pilot gate opens."""
import concurrent.futures as cf
import time
from campaign import ROOT,MAN,METHODS,worker

def run(m):
    while not (ROOT/'gates'/(m+'-pilot.json')).is_file():
        if (ROOT/'campaign.log').exists() and ('FAILED '+m+' ') in (ROOT/'campaign.log').read_text():
            return
        time.sleep(10)
    # Prefer later scenes in the frozen list. Scene locks also cover the main worker.
    for_job=list(reversed(list(MAN['mp3d']['full'])))
    def call(s): worker(m,'mp3d','full',s)
    with cf.ThreadPoolExecutor(max_workers=3 if m in ('partnr','mt_eqa') else 2) as pool:
        list(pool.map(call,for_job))

if __name__=='__main__':
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run,METHODS))
