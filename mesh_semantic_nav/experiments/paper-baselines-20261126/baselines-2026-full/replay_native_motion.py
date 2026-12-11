"""Replay every motion exception with the frozen simulator; never alter results."""
import concurrent.futures,gzip,hashlib,json,os,subprocess,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent
flags=json.loads((ROOT/'native-motion-flags.json').read_text())
groups=defaultdict(list)
for flag in flags['flags']:groups[flag['method'],flag['dataset'],flag['scene']].append(flag)
groups=list(sorted(groups.items()))

if len(sys.argv)==1:
    def run(index):
        key,_=groups[index]
        env=dict(os.environ,EVAL_DATASET=key[1],EVAL_SCENE=key[2],CUDA_VISIBLE_DEVICES=str([0,2,3,4][index%4]),
                 OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',PYTHONDONTWRITEBYTECODE='1')
        with (ROOT/'logs'/('motion-replay-'+str(index)+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-u',__file__,str(index)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,range(len(groups))))
    audits=[]
    for _,items in groups:
        for item in items:
            rel=Path(item['method'])/item['dataset']/item['scene']/(item['episode']+'.json.gz')
            payload=(ROOT/'motion-replays'/rel).read_bytes();r=json.loads(gzip.decompress(payload))
            audits.append(dict(key=[item[k] for k in ['method','dataset','scene','episode']],trace_sha256=item['trace_sha256'],
                               replay_sha256=hashlib.sha256(payload).hexdigest(),maximum_position_error_m=r['maximum_position_error_m'],
                               filter_events=len(r['filter_events']),status='passed'))
    report=dict(status='passed',scanned_records=flags['scanned_records'],flagged_records=len(audits),
                flags_sha256=hashlib.sha256((ROOT/'native-motion-flags.json').read_bytes()).hexdigest(),records=audits,
                explanation='All flagged translations reproduce under saved-action replay. Habitat applies its NavMesh movement filter after body rotations; recorded filter inputs and outputs explain each translation. Original positions, path lengths, and official scores remain unchanged.')
    (ROOT/'native-motion-replay-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ALL_MOTION_REPLAYS_PASSED',len(audits),flush=True)
    raise SystemExit(0)

import numpy as np
from native2026_common import inputs,habitat,read_write,reset,pose_dict
from habitat.config.default_structured_configs import HabitatSimRGBSensorConfig,HabitatSimDepthSensorConfig
(method,dataset_name,scene),items=groups[int(sys.argv[1])]
os.environ['EVAL_IDS']=json.dumps([item['episode'] for item in items])
dataset,cfg,maps,cam,*_=inputs(scene,True)
with read_write(cfg):
    cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=0
    if method=='ovsegdt_gt_mask':
        cfg.habitat.simulator.type='Sim-v0'
        cfg.habitat.simulator.agents.main_agent.sim_sensors={
            'rgb_sensor':HabitatSimRGBSensorConfig(width=360,height=640,hfov=42,position=[0,1.31,0])}
    else:
        cfg.habitat.simulator.agents.main_agent.sim_sensors={
            'rgb_sensor':HabitatSimRGBSensorConfig(width=256,height=256,hfov=90,position=[0,float(cam[0]),0]),
            'depth_sensor':HabitatSimDepthSensorConfig(width=256,height=256,hfov=90,position=[0,float(cam[0]),0],min_depth=0.,max_depth=10.,normalize_depth=False)}
with habitat.Env(config=cfg,dataset=dataset) as env:
    episodes={ep.episode_id:ep for ep in dataset.episodes}
    for flag in items:
        rel=Path(method)/dataset_name/scene/(flag['episode']+'.json.gz')
        payload=(ROOT/'results'/rel).read_bytes();assert hashlib.sha256(payload).hexdigest()==flag['trace_sha256']
        original=json.loads(gzip.decompress(payload));ep=episodes[flag['episode']]
        _,initial,seed=reset(env,ep);positions=[env.sim.get_agent_state().position.tolist()]
        events={e['step']:e for e in flag['events']};filter_events=[];current_step=-1
        controls=env.sim.get_agent(0).controls;original_filter=controls.move_filter_fn
        def observed_filter(start,end):
            filtered=original_filter(start,end)
            if current_step in events:
                filter_events.append(dict(step=current_step,start=np.asarray(start).tolist(),
                    unfiltered_end=np.asarray(end).tolist(),filtered_end=np.asarray(filtered).tolist()))
            return filtered
        controls.move_filter_fn=observed_filter
        try:
            for current_step,action in enumerate(original['actions']):
                env.step(action);positions.append(env.sim.get_agent_state().position.tolist())
        finally:controls.move_filter_fn=original_filter
        metrics=env.get_metrics();state=env.sim.get_agent_state()
        maximum=float(np.linalg.norm(np.asarray(positions)-np.asarray(original['positions']),axis=1).max())
        assert maximum<1e-5,(rel,maximum)
        assert int(metrics['success'])==original['success']
        assert abs(float(metrics['spl'])-original['spl'])<1e-6
        assert abs(float(metrics['distance_to_goal'])-original['final'])<1e-5
        assert {k:pose_dict(v) for k,v in state.sensor_states.items()}==original['sensor_poses']
        assert pose_dict(state)==original['final_pose']
        assert {e['step'] for e in filter_events}==set(events)
        for event in filter_events:
            i=event['step']
            assert np.linalg.norm(np.asarray(event['start'])-event['unfiltered_end'])<1e-5
            assert np.linalg.norm(np.asarray(event['filtered_end'])-positions[i+1])<1e-5
            assert np.linalg.norm(np.asarray(event['start'])-positions[i])<1e-5
        record=dict(method=method,dataset=dataset_name,scene=scene,episode=ep.episode_id,
                    source_trace_sha256=flag['trace_sha256'],actions=original['actions'],positions=positions,
                    success=int(metrics['success']),spl=float(metrics['spl']),final=float(metrics['distance_to_goal']),
                    final_pose=pose_dict(state),sensor_poses={k:pose_dict(v) for k,v in state.sensor_states.items()},
                    maximum_position_error_m=maximum,filter_events=filter_events)
        destination=ROOT/'motion-replays'/rel;destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(gzip.compress(json.dumps(record,allow_nan=False).encode()))
        print('MOTION_REPLAY_PASSED',str(rel),'max_error',maximum,'filter_events',len(filter_events),flush=True)
