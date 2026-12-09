import sys,os,json,gzip,subprocess,concurrent.futures,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'baselines';OUT.mkdir(exist_ok=True)
METHODS=['mapg','partnr','mt_eqa','ok_robot','hovsg','bim','habitat_snap']
def launch(method,scene,control=False):
 log=OUT/('control-' if control else 'run-');log=Path(str(log)+method+'-'+scene+'.log')
 args=[sys.executable,'-u',str(ROOT/'fresh_baselines.py'),method,scene]+(['control'] if control else [])
 with log.open('w') as f:r=subprocess.run(args,stdout=f,stderr=f)
 print('FINISHED',method,scene,'control' if control else 'full',r.returncode,flush=True)
 if r.returncode:raise RuntimeError(str(log))
if __name__=='__main__':
 lock=(OUT/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  if not (OUT/'controls-passed.json').exists():
   list(pool.map(lambda m:launch(m,'102343992',True),METHODS))
   (OUT/'controls-passed.json').write_text(json.dumps({'methods':METHODS,'scene':'102343992','episode':'0','exact_actions_positions_scores':True}))
  scenes=json.loads((ROOT/'fresh-frozen.json').read_bytes())['selected']
  jobs=[(m,s) for s in scenes for m in METHODS]
  list(pool.map(lambda p:launch(*p),jobs))
 print('ALL_BASELINES_COMPLETE',flush=True)
