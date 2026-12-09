"""Run every frozen episode, resuming only already completed result files."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
method=sys.argv[1]
script,gpu={'threediff_mesh_stop':('floverse_transfer.py','4'),'ovsegdt_gt_mask':('ovseg_transfer.py','5')}[method]
manifest=json.loads((ROOT.parent/'fresh-evaluation-20261201/fresh-frozen.json').read_text())
env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2')
begin=time.monotonic()
for scene,ids in manifest['tasks'].items():
    print('SCENE_START',method,scene,len(ids),flush=True)
    with (ROOT/'logs'/(method+'-'+scene+'.log')).open('a') as log:
        result=subprocess.run([sys.executable,'-u',str(ROOT/script),scene],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    assert result.returncode==0,('SCENE_ERROR',scene,result.returncode)
    for episode in ids:assert (ROOT/'results'/method/scene/(str(episode)+'.json.gz')).is_file(),(scene,episode)
    print('SCENE_COMPLETE',method,scene,flush=True)
print('CAMPAIGN_COMPLETE',method,time.monotonic()-begin,flush=True)
