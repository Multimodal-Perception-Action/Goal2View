"""Same validated policy/scorer interface, extended to the original full cohorts."""
import gzip,hashlib,json,math,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'baselines-2026'
E=Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
DATASET=os.environ.get('EVAL_DATASET','hssd')
assert DATASET in ('hssd','mp3d')
os.environ.setdefault('E',str(E))
os.environ.setdefault('RELEASE',str(E.parents[1]/'datasets/navigation-benchmarks-20261125'))
os.environ.setdefault('W',str(ROOT/'runtime'))
RUNTIME=Path('/amax/lijingxuan/glmap-runtime/hssd-paired-20261126')
SIM=RUNTIME/'sim025/lib/python3.9/site-packages'
sys.path[:0]=[str(RUNTIME/'src/habitat-lab-0.2.5/habitat-lab'),
             str(SIM/'habitat_sim-0.2.5-py3.9-linux-x86_64.egg'),str(SIM),
             str(E/'known-mesh-external-v1'),str(E/'visibility-endpoint-v1/ray-deps')]
from run_scene import habitat,read_write,inputs as development_inputs
MANIFEST_BYTES=(ROOT/'full-manifest.json').read_bytes()
MANIFEST_HASH=hashlib.sha256(MANIFEST_BYTES).hexdigest()
MANIFEST=json.loads(MANIFEST_BYTES)
VERIFIED_PROTOCOLS={}
def verify_protocol(method):
    spec=json.loads((ROOT/'frozen-native-protocol.json').read_text())['methods'][method]
    assert spec['full_manifest_sha256']==MANIFEST_HASH
    for filename,expected in spec['file_sha256'].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==expected,filename
    VERIFIED_PROTOCOLS[method]=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    print('FROZEN_FULL_PROTOCOL_VERIFIED',method,DATASET,VERIFIED_PROTOCOLS[method],flush=True)
def inputs(scene,control=False):
    all_ids=MANIFEST['tasks'][DATASET][scene]
    ids=json.loads(os.environ['EVAL_IDS']) if 'EVAL_IDS' in os.environ else (['0'] if DATASET=='hssd' else ['37']) if control else all_ids
    assert ids and len(ids)==len(set(ids)) and set(ids)<=set(all_ids)
    return development_inputs(DATASET,scene,ids)
def reset(env,episode):
    key=episode.scene_id+'/'+episode.episode_id
    seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%(2**31-1)
    env.current_episode=episode;env.seed(seed);obs=env.reset()
    state=env.sim.get_agent_state()
    assert np.linalg.norm(state.position-episode.start_position)<.001
    initial=float(env.get_metrics()['distance_to_goal'])
    scene=os.environ.get('EVAL_SCENE')
    if scene is None:
        matching=[s for s in MANIFEST['tasks'][DATASET] if s in episode.scene_id]
        assert len(matching)==1,(matching,episode.scene_id)
        scene=matching[0]
    ref=MANIFEST['references'][DATASET+'/'+scene+'/'+episode.episode_id]
    assert ref['category']==episode.object_category and np.linalg.norm(state.position-ref['start'])<1e-5
    if ref['initial'] is None:assert not math.isfinite(initial)
    else:assert abs(initial-ref['initial'])<1e-4,(scene,episode.episode_id,initial,ref['initial'])
    return obs,initial,seed
def pose_dict(state):
    q=state.rotation
    return {'position':state.position.tolist(),'rotation_xyzw':[float(q.x),float(q.y),float(q.z),float(q.w)]}
def save(env,episode,initial,actions,positions,method,scene,control,details):
    metrics=env.get_metrics();hit=int(metrics['success']);distance=float(metrics['distance_to_goal'])
    raw_spl=float(metrics['spl']);valid=math.isfinite(initial) and initial>0
    spl=raw_spl if valid else None
    length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
    assert len(positions)==len(actions)+1 and 0<len(actions)<=500
    assert hit==int(actions[-1]==0 and distance<.1)
    if valid:assert abs(spl-hit*initial/max(initial,length))<1e-4
    state=env.sim.get_agent_state()
    row=dict(method=method,dataset=DATASET,scene=scene,episode=episode.episode_id,
             category=episode.object_category,initial=initial if math.isfinite(initial) else None,
             success=hit,spl=spl,final=distance if math.isfinite(distance) else None,length_m=length,
             actions=actions,positions=positions,final_pose=pose_dict(state),
             sensor_poses={k:pose_dict(v) for k,v in state.sensor_states.items()},
             manifest_sha256=MANIFEST_HASH,method_protocol_sha256=VERIFIED_PROTOCOLS.get(method),**details)
    out=ROOT/('controls' if control else 'results')/method/DATASET/scene
    out.mkdir(parents=True,exist_ok=True)
    target=out/(episode.episode_id+'.json.gz');tmp=target.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(row,allow_nan=False).encode()));tmp.replace(target)
    print('EPISODE_COMPLETE',method,DATASET,scene,episode.episode_id,hit,spl,flush=True)
    return row
def camera_mask(rays,sensor_state,hfov,height,width,target_ids):
    import quaternion
    yy,xx=np.mgrid[:height,:width]
    focal=width/(2*np.tan(np.deg2rad(hfov)/2))
    dirs=np.stack(((xx+.5-width/2)/focal,-(yy+.5-height/2)/focal,-np.ones_like(xx)),axis=-1).reshape(-1,3)
    dirs=dirs@quaternion.as_rotation_matrix(sensor_state.rotation).T
    directions=np.ascontiguousarray(dirs,dtype='f4')
    origins=np.ascontiguousarray(np.broadcast_to(sensor_state.position,dirs.shape),dtype='f4')
    hit=rays.scene.run(origins,directions,output=1)['primID'];valid=hit>=0
    mask=np.zeros(len(hit),bool);mask[valid]=np.isin(rays.owners[hit[valid]],target_ids)
    return mask.reshape(height,width)
