import sys,time,json,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
assert (ROOT/'fresh-frozen.json').exists()
assert (ROOT/'control-replay-passed.json').exists()
def execute(args,log):
 with (ROOT/log).open('w') as stream:
  rc=subprocess.run([sys.executable,'-u',*args],stdout=stream,stderr=subprocess.STDOUT).returncode
 print('FINISHED',log,rc,flush=True);return rc
scenes=json.loads((ROOT/'fresh-frozen.json').read_text())['selected']
with (ROOT/'prepare.log').open('w') as prep_log,ThreadPoolExecutor(2) as pool:
 prep=subprocess.Popen([sys.executable,'-u',str(ROOT/'fresh_prepare.py')],stdout=prep_log,stderr=subprocess.STDOUT)
 jobs={}
 while len(jobs)<len(scenes):
  for s in scenes:
   if s not in jobs and (ROOT/'assets'/s/'ready.json').exists():
    jobs[s]=pool.submit(execute,[str(ROOT/'fresh_run.py'),s],'run-'+s+'.log');print('SCHEDULED',s,flush=True)
  if prep.poll() not in (None,0):
   print('PREP_FAILED',prep.returncode,flush=True);break
  time.sleep(5)
 errors={s:f.result() for s,f in jobs.items()}
 print('PREP_EXIT',prep.wait(),flush=True)
 execute([str(ROOT/'fresh_summarize.py')],'summary.log')
 print('CAMPAIGN_COMPLETE',errors,flush=True)
