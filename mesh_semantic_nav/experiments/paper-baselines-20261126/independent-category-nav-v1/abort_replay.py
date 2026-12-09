"""Check fail-without-STOP using the original Habitat scorer; no synthetic endpoint or score."""
import csv
import gzip
import json
import math
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
def is_abort(r):
    return r['reason'] not in ('method_arrived','confirmed_visible_region','step_limit')
def scene(ds,sc):
    from run import seed, habitat, np, finite, atomic
    import run_scene
    # Only original habitat episode/scene configuration and actual actions are needed.
    run_scene.capture_geometry=lambda loader:None
    prefix=ROOT/'stop-audit'/ds/sc
    with (ROOT/'results/episodes.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['dataset']==ds and r['scene']==sc and is_abort(r)]
    rows=[r for r in rows if not (prefix/(r['episode'].split('/')[1]+'-'+r['method']+'.json')).is_file()]
    if not rows:return
    ids=sorted(set(r['episode'].split('/')[1] for r in rows))
    data,cfg,*_=run_scene.inputs(ds,sc,ids)
    instances={e.episode_id:e for e in data.episodes}
    with habitat.Env(config=cfg,dataset=data) as env:
        for r in rows:
            key=r['episode'];i=key.split('/')[1];method=r['method']
            if method=='ours':
                with gzip.open(E/'category-all-standpoints-v1/fast/episodes'/ds/(key+'.json.gz')) as f:
                    raw=json.load(f)['methods']['ours']
            else:
                with gzip.open(ROOT/'episodes'/method/ds/(key+'.json.gz')) as f:raw=json.load(f)
            assert raw['actions'][-1]==0 and 0 not in raw['actions'][:-1]
            env.current_episode=instances[i];env.seed(seed(key));env.reset()
            assert env.sim.get_agent_state().position.tolist()==raw['positions'][0]
            for t,act in enumerate(raw['actions'][:-1]):
                env.step(act)
                assert env.sim.get_agent_state().position.tolist()==raw['positions'][t+1]
            end=env.sim.get_agent_state().position.tolist()
            assert end==raw['positions'][-1]
            n=0
            # ObjectNav has no discrete abort action. The evaluator holds position by
            # turning until its 500-step horizon, without ever reporting a policy STOP.
            while not env.episode_over:
                env.step(2);n+=1
            held=env.sim.get_agent_state().position.tolist()
            assert n+len(raw['actions'])-1==500,(key,method,n,len(raw['actions']))
            scores=env.get_metrics()
            s=int(scores['success']);spl=finite(scores['spl'])
            assert s==0 and spl in (0.,None)
            final=finite(scores['distance_to_goal'])
            atomic(prefix/(i+'-'+method+'.json'),json.dumps(dict(key=key,method=method,original=raw['success'],
               reason=r['reason'],prefix_actions=len(raw['actions'])-1,evaluator_turns=n,score=s,spl=spl,
               abort_position=end,horizon_position=held,simulator_displacement_m=math.dist(end,held),
               abort_distance=raw['final'],horizon_distance=final)).encode())
def collect():
    import collections,statistics
    from report import write_csv
    path=ROOT/'results'
    rows=list(csv.DictReader((path/'episodes.csv').open()))
    summaries=collections.defaultdict(list)
    cleaned=[]
    for r in rows:
        strict=int(r['success']);spl=float(r['spl']) if r['spl'] else None
        if is_abort(r):
            i=r['episode'].split('/')[1]
            rec=json.loads((ROOT/'stop-audit'/r['dataset']/r['scene']/(i+'-'+r['method']+'.json')).read_bytes())
            assert rec['key']==r['episode'] and rec['original']==strict
            strict=rec['score']
            if spl is not None:spl=rec['spl']
        t=dict(dataset=r['dataset'],episode=r['episode'],method=r['method'],reason=r['reason'],
               original_hits=int(r['success']),method_stop_hit=strict,method_stop_spl=spl)
        cleaned.append(t)
        summaries[r['dataset'],r['method']].append(t)
    assert len(cleaned)==17215
    counts=[]
    for (d,m),rs in summaries.items():
        valid=[r['method_stop_spl'] for r in rs if r['method_stop_spl'] is not None]
        counts.append(dict(dataset=d,method=m,n=len(rs),valid_spl=len(valid),abort_replays=sum(is_abort(r) for r in rs),
            removed_abort_hits=sum(r['original_hits']-r['method_stop_hit'] for r in rs),
            hits=sum(r['method_stop_hit'] for r in rs),sr=statistics.mean(r['method_stop_hit'] for r in rs),spl=statistics.mean(valid)))
    write_csv(path/'method-stop-episodes.csv',cleaned);write_csv(path/'method-stop-summary.csv',counts)
    print(json.dumps(counts),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:scene(*sys.argv[1:])
    else:
        from concurrent.futures import ThreadPoolExecutor
        import subprocess
        with (ROOT/'results/episodes.csv').open() as f:
            jobs=sorted(set((r['dataset'],r['scene']) for r in csv.DictReader(f) if is_abort(r)))
        logs=ROOT/'stop-audit-logs';logs.mkdir(exist_ok=True)
        def launch(job):
            with (logs/('-'.join(job)+'.log')).open('a') as log:
                subprocess.run(['bash',str(E/'mp3d-objectnav-transfer-v1/stage.sh'),__file__,*job],stdout=log,stderr=log,check=True)
        with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(launch,jobs))
        collect()
