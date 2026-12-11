"""Repair 2026 packaging incompatibilities in the isolated pinned 2025 runtime."""
from pathlib import Path
import os,subprocess,time,json
R=Path('/amax/lijingxuan/glmap-runtime/mesh-semantic-nav-20261112')
state=R/'bootstrap_status.json'
while True:
    rows=json.loads(state.read_text())
    if rows[-1]['stage']=='bootstrap' and rows[-1]['state'] in {'complete','failed'}:break
    time.sleep(10)
env=os.environ.copy();env.update(CONDA_PREFIX=str(R/'env'),PATH=str(R/'env/bin')+':'+env['PATH'],
    PIP_INDEX_URL='https://pypi.tuna.tsinghua.edu.cn/simple',PIP_CONSTRAINT=str(R/'bootstrap-constraints.txt'),
    TMPDIR=str(R/'tmp'),PIP_DISABLE_PIP_VERSION_CHECK='1',OMNI_KIT_ACCEPT_EULA='YES')
py=str(R/'env/bin/python')
def run(args):
    print('RUN',args,flush=True);subprocess.run([py,'-m','pip',*args],env=env,check=True)
run(['install','setuptools==80.9.0','wheel==0.45.1'])
run(['install','--no-build-isolation','flatdict==4.0.1'])
run(['install','--no-build-isolation','-e',str(R/'IsaacLab/source/isaaclab')])
run(['install','ipython==8.30.0','psutil==5.9.8'])
run(['install','--no-deps','-e',str(R/'source')])
freeze=subprocess.run([py,'-m','pip','freeze'],capture_output=True,text=True,check=True)
(R/'environment-lock.txt').write_text(freeze.stdout)
check=subprocess.run([py,'-m','pip','check'],capture_output=True,text=True)
(R/'logs/dependency-check.txt').write_text(check.stdout+check.stderr)
verify=subprocess.run([py,'-c','import importlib.metadata as m; print({n:m.version(n) for n in ["isaacsim","isaaclab","isaaclab_rl","rsl-rl-lib","torch","gymnasium"]})'],capture_output=True,text=True,check=True)
print(verify.stdout,flush=True)
(R/'lab_repair_status.json').write_text(json.dumps({'state':'complete','dependency_check_returncode':check.returncode,'versions':verify.stdout},indent=2))
