import os, subprocess, pathlib, sys, json, time
from concurrent.futures import ThreadPoolExecutor
p=pathlib.Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/known-mesh-external-v1')
p.mkdir(parents=True,exist_ok=True)
repo=p/'sources'
repo.mkdir(exist_ok=True)
repos={'ok-robot':'ok-robot/ok-robot','OpenMap':'openmap-project/OpenMap','MAPG':'lakshya-asu/Meanings-Measurements-Multi-Agent-Probabilistic-Grounding','USA':'codekansas/usa','FloVerse':'wikiahuang/floverse','S-Path':'snt-arg/spath_ros','GPP-BIM':'janstueh/navbim'}
def get(t):
    name,url=t
    dest=repo/name
    if not (dest/'.git').exists():
        ret=subprocess.run(['git','-c','http.lowSpeedLimit=500','-c','http.lowSpeedTime=20','clone','--depth','1','https://github.com/'+url+'.git',str(dest)],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=150)
        if ret.returncode:return name,ret.stdout[-350:]
    return name,subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
with ThreadPoolExecutor(max_workers=5) as pool:
    for pair in pool.map(get,repos.items()):print(*pair,flush=True)
