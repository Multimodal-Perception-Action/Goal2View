import concurrent.futures,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
jobs=[('ovsegdt_gt_mask','hssd','102343992','0','0'),('threediff_mesh_stop','hssd','102343992','0','3'),
      ('ovsegdt_gt_mask','mp3d','2azQ1b91cZZ','37','4'),('threediff_mesh_stop','mp3d','2azQ1b91cZZ','37','6')]
def audit(job):
    method,dataset,scene,episode,gpu=job
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,EVAL_DATASET=dataset,EVAL_SCENE=scene,
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet')
    with (ROOT/'logs'/('audit-'+method+'-'+dataset+'.log')).open('w') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'audit_controls.py'),method,scene,episode],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('CONTROL_PASSED',method,dataset,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(audit,jobs))
env=dict(os.environ,CUDA_VISIBLE_DEVICES='6',EVAL_DATASET='hssd',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
with (ROOT/'logs/audit-nonfinite.log').open('w') as log:
    subprocess.run([sys.executable,'-u',str(ROOT/'audit_invalid.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,'-u',str(ROOT/'freeze_full.py')],cwd=ROOT,check=True)
subprocess.run([sys.executable,'-u',str(ROOT/'campaign_full.py')],cwd=ROOT,check=True)
