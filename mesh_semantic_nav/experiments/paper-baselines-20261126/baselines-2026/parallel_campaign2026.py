"""One immutable rollout process per building; preserve the existing first worker."""
import concurrent.futures,gzip,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
method=sys.argv[1]
adopt=int(sys.argv[2]) if len(sys.argv)>2 else None
script,gpus={'threediff_mesh_stop':('floverse_transfer.py',[4,2,6,4,2]),
             'ovsegdt_gt_mask':('ovseg_transfer.py',[5,3,7,5,3])}[method]
manifest=json.loads((ROOT.parent/'fresh-evaluation-20261201/fresh-frozen.json').read_text())
def run(item):
    index,(scene,ids)=item
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpus[index]),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    print('SCENE_START',method,scene,len(ids),'GPU',gpus[index],flush=True)
    if index==0 and adopt is not None:
        status=Path('/proc')/str(adopt)/'status'
        while status.exists():
            try:
                if 'State:\tZ' in status.read_text():break
            except FileNotFoundError:break
            time.sleep(10)
    else:
        with (ROOT/'logs'/(method+'-'+scene+'.log')).open('a') as log:
            result=subprocess.run([sys.executable,'-u',str(ROOT/script),scene],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert result.returncode==0,('SCENE_ERROR',scene,result.returncode)
    for episode in ids:
        p=ROOT/'results'/method/scene/(str(episode)+'.json.gz')
        assert p.is_file(),(scene,episode)
        r=json.loads(gzip.decompress(p.read_bytes()));assert r['method_protocol_sha256']
    print('SCENE_COMPLETE',method,scene,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    results=list(pool.map(run,enumerate(manifest['tasks'].items())))
print('CAMPAIGN_COMPLETE',method,flush=True)
