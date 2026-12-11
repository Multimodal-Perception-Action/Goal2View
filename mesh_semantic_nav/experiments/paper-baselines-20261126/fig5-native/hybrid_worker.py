"""Branch frozen native action prefixes into the unchanged DualStance controller.

Only native action intent and actual position history govern the handoff. Neither
the official goal viewpoints nor evaluation scores are exposed to either policy.
"""
import collections,gzip,hashlib,importlib.util,json,math,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
NATIVE=Path('/amax/zejian/dualstance-review-20261201/baselines-2026-full')
E=Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
sys.path.insert(0,str(NATIVE))
from native2026_common import inputs,habitat,read_write,reset,pose_dict,DATASET,MANIFEST_HASH
from habitat.config.default_structured_configs import HabitatSimRGBSensorConfig,HabitatSimDepthSensorConfig
sys.path[:0]=[str(E/'final-stop-height-v1'),str(E/'instance-observability-v1'),str(E/'visible-stop-147-independent-v1')]
spec=importlib.util.spec_from_file_location('fig5_frozen_final',E/'final-stop-height-v1/run.py')
final=importlib.util.module_from_spec(spec);spec.loader.exec_module(final)
from surface import Surface
LABELS=['stop','move_forward','turn_left','turn_right','look_up','look_down']

def digest(payload):return hashlib.sha256(payload).hexdigest()
def read(path):return json.loads(gzip.decompress(path.read_bytes()))
def finite(v):return float(v) if math.isfinite(v) else None
def write(path,row):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(row,allow_nan=False,separators=(',',':')).encode()));tmp.replace(path)
def stalled(points):
    if len(points)!=48:return False
    trail=np.asarray(points)
    return bool(np.linalg.norm(trail[-1]-trail[0])<.45 and np.linalg.norm(trail-trail[-1],axis=1).max()<1.)
def pool_digest(actor):
    mask=actor.islands==actor.pf.get_island(actor.sim.get_agent_state().position.astype('f4'))
    return digest(np.ascontiguousarray(actor.pts[mask]).tobytes()+np.ascontiguousarray(actor.owners[mask]).tobytes())

scene=sys.argv[1];ids=json.loads(os.environ['EVAL_IDS']);control='--control' in sys.argv
os.environ['EVAL_SCENE']=scene
protocol_bytes=(ROOT/'frozen-protocol.json').read_bytes();protocol=json.loads(protocol_bytes)
protocol_hash=digest(protocol_bytes)
assert protocol['manifest_sha256']==MANIFEST_HASH
for path,h in protocol['code_sha256'].items():assert digest(Path(path).read_bytes())==h,('changed frozen code',path)
for method in protocol['methods']:
    for eid in ids:
        key='/'.join([method,DATASET,scene,eid]);p=ROOT/'independent-traces'/method/DATASET/scene/(eid+'.json.gz')
        assert digest(p.read_bytes())==protocol['baseline_trace_sha256'][key]
data,cfg,maps,camera,(rays,vertices,faces)=inputs(scene)
settings=cfg.habitat.simulator
cache=E/'pool-planner-cross-v1/cache-route'/DATASET
for category in {ep.object_category for ep in data.episodes}:
    p=cache/scene/(category.replace('/','_')+'.npz')
    assert digest(p.read_bytes())==protocol['pool_sha256'][str(p)]
outfolder='controls' if control else 'results'
control_checks=[]

for method in protocol['methods']:
    with read_write(cfg):
        cfg.habitat.simulator.type='Sim-v0';cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=0
        if method=='ovsegdt_gt_mask':
            cfg.habitat.simulator.agents.main_agent.sim_sensors={
                'rgb_sensor':HabitatSimRGBSensorConfig(width=360,height=640,hfov=42,position=[0,1.31,0])}
        else:
            cfg.habitat.simulator.agents.main_agent.sim_sensors={
                'rgb_sensor':HabitatSimRGBSensorConfig(width=256,height=256,hfov=90,position=[0,float(camera[0]),0]),
                'depth_sensor':HabitatSimDepthSensorConfig(width=256,height=256,hfov=90,position=[0,float(camera[0]),0],min_depth=0.,max_depth=10.,normalize_depth=False)}
    with habitat.Env(config=cfg,dataset=data) as env:
        surf=Surface(env.sim.pathfinder,maps,scene,rays,camera,settings.forward_step_size,math.radians(settings.turn_angle),cache)
        for ep in data.episodes:
            destination=ROOT/outfolder/method/DATASET/scene/(ep.episode_id+'.json.gz')
            if destination.exists():continue
            source_path=ROOT/'independent-traces'/method/DATASET/scene/(ep.episode_id+'.json.gz')
            baseline_bytes=source_path.read_bytes();baseline=json.loads(gzip.decompress(baseline_bytes))
            native_actions=tuple(baseline['actions']);native_positions=np.asarray(baseline['positions'])
            if control:
                reset(env,ep);errors=[]
                for k,action in enumerate(native_actions):
                    env.step(action);errors.append(float(np.linalg.norm(env.sim.get_agent_state().position-native_positions[k+1])))
                st=env.sim.get_agent_state();metrics=env.get_metrics()
                assert max(errors)<1e-5 and int(metrics['success'])==baseline['success']
                assert abs(float(metrics['spl'])-baseline['spl'])<1e-6
                assert {k:pose_dict(v) for k,v in st.sensor_states.items()}==baseline['sensor_poses']
                assert pose_dict(st)==baseline['final_pose']
                reset(env,ep)
                old=read(E/'final-stop-height-v1/runs/no_stop_check'/DATASET/scene/(ep.episode_id+'.json.gz'))
                actor=final.Policy(env.sim,surf,ep.object_category,'no_stop_check',float(env.sim.get_agent_state().position[1]),.5)
                checks=[]
                for k,reference_action in enumerate(old['actions']):
                    action=actor.act().lower();assert action==reference_action,(method,scene,k,action,reference_action)
                    env.step(action);checks.append(float(np.linalg.norm(env.sim.get_agent_state().position-old['positions'][k+1])))
                assert env.episode_over and max(checks)<1e-5
                metrics=env.get_metrics();assert int(metrics['success'])==old['success'] and abs(float(metrics['spl'])-old['spl'])<1e-6
                control_checks.append(dict(method=method,native_replay_max_error_m=max(errors),dualstance_replay_max_error_m=max(checks),status='passed'))
            _,initial,seed=reset(env,ep);begin=time.monotonic()
            actions=[];positions=[env.sim.get_agent_state().position.tolist()];recent=collections.deque(maxlen=48)
            actor=None;handoff=None;prefix_max_error=0.
            while not env.episode_over:
                state=env.sim.get_agent_state();position=state.position.copy();k=len(actions)
                if actor is None:
                    error=float(np.linalg.norm(position-native_positions[k]));prefix_max_error=max(prefix_max_error,error)
                    assert error<1e-5,(method,scene,ep.episode_id,k,'prefix diverged',error)
                    recent.append(position);intent=native_actions[k]
                    if intent==0 or stalled(recent):
                        actor=final.Policy(env.sim,surf,ep.object_category,'no_stop_check',float(position[1]),.5)
                        handoff=dict(step=k,reason='native_stop' if intent==0 else '48_step_stall',native_intent=intent,
                                     position=position.tolist(),pose=pose_dict(state),remaining_actions=500-k,pool_digest=pool_digest(actor))
                action=LABELS.index(actor.act().lower()) if actor is not None else intent
                env.step(action);actions.append(action);positions.append(env.sim.get_agent_state().position.tolist())
                if actor is None:
                    error=float(np.linalg.norm(np.asarray(positions[-1])-native_positions[len(actions)]));prefix_max_error=max(prefix_max_error,error)
                    assert error<1e-5,(method,scene,ep.episode_id,k,'prefix action mismatch',error)
            metrics=env.get_metrics();length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
            hit=int(metrics['success']);distance=finite(metrics['distance_to_goal']);valid=math.isfinite(initial) and initial>0
            spl=float(metrics['spl']) if valid else None
            assert hit==int(actions[-1]==0 and distance is not None and distance<.1)
            assert 0<len(actions)<=500 and (spl is None or abs(spl-hit*initial/max(initial,length))<1e-4)
            if handoff is None:
                assert actions==list(native_actions) and np.max(np.linalg.norm(np.asarray(positions)-native_positions,axis=1))<1e-5
                assert hit==baseline['success'] and spl==baseline['spl']
            state=env.sim.get_agent_state()
            row=dict(method=method,dataset=DATASET,scene=scene,episode=ep.episode_id,category=ep.object_category,
                initial=finite(initial),success=hit,spl=spl,final=distance,length_m=length,actions=actions,positions=positions,
                manifest_sha256=MANIFEST_HASH,protocol_sha256=protocol_hash,baseline_trace_sha256=digest(baseline_bytes),
                prefix_max_position_error_m=prefix_max_error,handoff=handoff,seed=seed,
                final_pose=pose_dict(state),sensor_poses={k:pose_dict(v) for k,v in state.sensor_states.items()},
                plans=actor.trace if actor is not None else [],events=actor.events if actor is not None else [],
                reason=actor.stop_reason if actor is not None else 'native_action_limit',seconds=time.monotonic()-begin)
            write(destination,row)
            print('HYBRID_EPISODE_COMPLETE',method,DATASET,scene,ep.episode_id,hit,spl,'handoff',None if handoff is None else handoff['step'],flush=True)
if control:
    (ROOT/'controls'/('checks-'+DATASET+'-'+scene+'.json')).write_text(json.dumps(control_checks,indent=2)+'\n')
    print('NATIVE_AND_DUALSTANCE_CONTROLS_PASSED',DATASET,scene,flush=True)
