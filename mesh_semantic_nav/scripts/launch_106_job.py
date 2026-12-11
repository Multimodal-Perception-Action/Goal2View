"""Launch one explicit project job detached, with scoped libraries and output logs.

Usage on 106: python launch_106_job.py LABEL -- SCRIPT_OR_-m ARGS...
Never terminates existing processes or changes global server configuration.
"""
from pathlib import Path
import os,subprocess,sys,json,shutil,hashlib
R=Path(__file__).resolve().parents[2]
label=sys.argv[1];args=sys.argv[2:]
if args and args[0]=='--':args=args[1:]
if not label.replace('-','').replace('_','').isalnum():raise ValueError('Invalid label')
log=R/'logs'/f'{label}.log'
if log.exists():raise FileExistsError(log)
snapshot=R/'runs'/label/'source';snapshot.mkdir(parents=True,exist_ok=False)
for name in ['src','scripts','configs','tests']:
    shutil.copytree(R/'source'/name,snapshot/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ['pyproject.toml','README.md','RUNBOOK.md','INSTALL.md']:
    if (R/'source'/name).exists():shutil.copy2(R/'source'/name,snapshot/name)
manifest={p.relative_to(snapshot).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*') if p.is_file()}
(snapshot.parent/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
freeze=subprocess.run([str(R/'env/bin/python'),'-m','pip','freeze'],capture_output=True,text=True,check=True)
(snapshot.parent/'environment-freeze.txt').write_text(freeze.stdout)
asset_manifest={}
for p in sorted((R/'assets').rglob('*')):
    if p.is_file() and p.suffix.lower() in {'.usd','.usda','.usdc','.pt','.pth'}:
        h=hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
        asset_manifest[p.relative_to(R/'assets').as_posix()]={'sha256':h.hexdigest(),'bytes':p.stat().st_size}
(snapshot.parent/'asset_manifest.json').write_text(json.dumps(asset_manifest,indent=2))
args=[str(snapshot/Path(s).relative_to(R/'source')) if s.startswith(str(R/'source')+'/') else s for s in args]
env=os.environ.copy();env.update(PYTHONPATH=str(R/'source/src')+':'+str(R/'IsaacLab/source/isaaclab'),OMNI_KIT_ACCEPT_EULA='YES',ACCEPT_EULA='Y',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MESHNAV_JETBOT_USD=str(R/'assets/nvidia/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd'),MESHNAV_GO2_USD=str(R/'assets/nvidia/Isaac/Robots/Unitree/Go2/go2.usd'),LD_LIBRARY_PATH=str(R/'sysroot/usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''))
env['MESHNAV_GO2_USD']=str(R/'assets/nvidia/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd')
env['PYTHONPATH']=str(snapshot/'src')+':'+str(R/'IsaacLab/source/isaaclab');env['MESHNAV_SOURCE_ROOT']=str(snapshot)
proc=subprocess.Popen([str(R/'env/bin/python'),'-u',str(snapshot/'scripts/run_recorded.py'),str(R/'logs'/f'{label}.exit.json'),'--',*args],env=env,stdout=log.open('w'),stderr=subprocess.STDOUT,start_new_session=True)
record={'pid':proc.pid,'args':args,'log':str(log)};(R/'logs'/f'{label}.pid.json').write_text(json.dumps(record));print(json.dumps(record))
