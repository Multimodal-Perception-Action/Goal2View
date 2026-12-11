"""Additional low-priority preassigned buildings after the two other suites retired."""
import concurrent.futures as cf
import os
from pathlib import Path
from campaign import ROOT, METHODS, DATASETS, manifest, one
from native_campaign import one as native_one
from campaign_parallel import processes

def known_active():
    active=set()
    for pid,cwd,args in processes():
        for name,lane in [('evaluate.py','original'),('native_run.py','native')]:
            f=os.fsencode(ROOT/name)
            if f in args:
                ix=args.index(f)
                if len(args)>ix+2:active.add((lane,args[ix+1].decode(),args[ix+2].decode()))
    return active

def missing(m,ds,scene):
    return len(list((ROOT/'episodes'/m/ds/scene).glob('*.json.gz')))<len(manifest(ds)['full'][scene])

def main():
    excluded=known_active()
    primary=[('hssd',s) for s in reversed(list(manifest('hssd')['full']))][:18]
    native=[('mp3d',s) for s in manifest('mp3d')['full']]
    print('excluded active',sorted(excluded),'primary reverse HSSD, native MP3D',flush=True)
    def launch_primary(j):
        ds,scene=j
        if ('original',ds,scene) in excluded:return
        missing_methods=tuple(m for m in METHODS if missing(m,ds,scene))
        if missing_methods:print('original',j,one(('full',ds,scene,missing_methods)),flush=True)
    def launch_native(j):
        import time
        ds,scene=j
        if ('native',ds,scene) in excluded:return
        while missing('partnr',ds,scene):time.sleep(15)
        if missing('mteqa224',ds,scene):print('native',j,native_one((ds,scene,'full')),flush=True)
    with cf.ThreadPoolExecutor(max_workers=3) as p,cf.ThreadPoolExecutor(max_workers=2) as n:
        tasks=[p.submit(launch_primary,x) for x in primary]+[n.submit(launch_native,x) for x in native]
        for t in cf.as_completed(tasks):t.result()
if __name__=='__main__':main()

