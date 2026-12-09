"""Bounded serial GPU acceptance queue, preserving every child exit and failure.

Run using system Python: queue.json contains explicit launcher labels and argv.
Does not expand datasets, terminate processes, or retry failed tests automatically.
"""
import json,pathlib,subprocess,sys,time,os
root=pathlib.Path(__file__).resolve().parents[2]
manifest=pathlib.Path(sys.argv[1]);spec=json.loads(manifest.read_text());items=spec['jobs']
for prerequisite in spec.get('wait_for',[]):
    while True:
        try:previous=json.loads(pathlib.Path(prerequisite).read_text())
        except (FileNotFoundError,json.JSONDecodeError):previous={}
        if previous.get('state')=='finished':break
        time.sleep(3)
for command in spec.get('preparation_commands',[]):subprocess.run(command,check=True)
state_path=manifest.with_suffix('.state.json');states=[]
for job in items:
    label=job['label'];exit_path=root/'logs'/f'{label}.exit.json'
    env=dict(os.environ,MESHNAV_JOB_TIMEOUT_S=str(job.get('max_wall_s',3600)))
    subprocess.run([sys.executable,str(root/'source/scripts/launch_106_job.py'),label,'--',*job['args']],check=True,env=env)
    # run_recorded writes a RUNNING marker immediately. Existence is not exit.
    while True:
        try:result=json.loads(exit_path.read_text())
        except (FileNotFoundError,json.JSONDecodeError):result={}
        if result.get('state')=='finished':break
        time.sleep(3)
    states.append({'label':label,**result})
    state_path.write_text(json.dumps(states,indent=2))
    print(json.dumps(states[-1]),flush=True)
