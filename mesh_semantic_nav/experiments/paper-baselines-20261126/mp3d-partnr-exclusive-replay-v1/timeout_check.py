"""Diagnose the 500-action tail. Compare the instrumented trajectory to its archived original."""
import csv
import gzip
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

BASE=Path(__file__).resolve().parent

def check_scene(scene, rows):
    from replay import AuditActor, inputs, seed, Surface, Scorer, CROSS, ACTIONS, wrap, habitat
    import numpy as np
    ids={r['key'].split('/')[1]: r for r in rows if r['scene']==scene}
    ds,cfg,maps,cam,(rays,v,f)=inputs('mp3d',scene,list(ids))
    h=cfg.habitat.simulator
    surf=None
    events=[]
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            row=ids[ep.episode_id]
            key=row['key']
            with gzip.open(BASE/'episodes'/(key+'.json.gz')) as stream:
                rec=json.load(stream)
            method=rec['loser']
            expected=rec['traces'][method]
            env.current_episode=ep
            env.seed(seed(key))
            env.reset()
            if surf is None:
                surf=Surface(env.sim.pathfinder,maps,scene,rays,cam,h.forward_step_size,math.radians(h.turn_angle),CROSS/'cache-route/mp3d')
                scorer=Scorer(surf,v,f,'mp3d')
            actor=AuditActor(env.sim,surf,ep.object_category,method,scorer,key)
            visual_turns=route_turns=near=0
            for t,old in enumerate(expected['actions']):
                actor.clock=t
                visual=False
                if t>=450:
                    pos,yaw=actor.pose()
                    i=actor.near_id(pos)
                    if i is not None:
                        near+=1
                        height,hf,vf=surf.camera
                        eye=pos.copy()
                        eye[1]+=height
                        q,heading=surf.rays.measure(eye,int(actor.owners[i]),yaw,hf,vf)
                        visual=q[0]<4/48 and abs(wrap(heading[0]-yaw))>actor.turn/2+1e-6
                action=actor.act().lower()
                assert ACTIONS[action]==old
                env.step(action)
                assert expected['positions'][t+1]==env.sim.get_agent_state().position.tolist()
                if t>=450 and old in (2,3):
                    visual_turns+=int(visual)
                    route_turns+=int(not visual)
            assert env.episode_over and len(expected['actions'])==500
            tail=np.array(expected['positions'][-51:])
            span=float(np.max(np.linalg.norm(tail[:,None]-tail[None,:],axis=2)))
            events.append(dict(key=key,loser=method,tail_span_m=span,tail_net_m=float(np.linalg.norm(tail[-1]-tail[0])),
                               steps_in_stop_cell=near,visibility_turns=visual_turns,path_follow_turns=route_turns,
                               forwards=expected['actions'][-50:].count(1)))
    assert len(events)==len(ids)
    folder=BASE/'timeout'
    folder.mkdir(exist_ok=True)
    (folder/(scene+'.json')).write_text(json.dumps(events))

def main():
    with (BASE/'逐任务诊断.csv').open(encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if r['loser_reason']=='step_limit']
    if len(sys.argv)>1:
        check_scene(sys.argv[1],rows)
        return
    scenes=sorted(set(r['scene'] for r in rows))
    def launch(scene):
        subprocess.run(['bash',str(BASE.parent/'mp3d-objectnav-transfer-v1/stage.sh'),str(BASE/'timeout_check.py'),scene],check=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(launch,scenes))
    events=[x for scene in scenes for x in json.loads((BASE/'timeout'/(scene+'.json')).read_text())]
    assert len(events)==len(set(x['key'] for x in events))==34
    with (BASE/'超时末段动作.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(events[0]))
        w.writeheader()
        w.writerows(events)

if __name__=='__main__':
    main()
