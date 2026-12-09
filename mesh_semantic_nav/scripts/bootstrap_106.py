"""Install ONLY in the dedicated task root. Run on 106, never imports old envs."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request
import zipfile
import email
import re

ROOT = Path('/amax/lijingxuan/glmap-runtime/mesh-semantic-nav-20261112')
RUNTIME = ROOT.parent
STATE = ROOT / 'bootstrap_status.json'
STAGES = []


def pinned_local_wheels():
    """Use local exact Isaac pins without forcing every cached package version."""
    wheels=list((ROOT/'wheels').glob('*.whl'))
    chosen=set((ROOT/'wheels').glob('isaacsim*.whl'))
    for wheel in list(chosen):
        with zipfile.ZipFile(wheel) as z:
            name=next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))
            metadata=email.message_from_bytes(z.read(name))
        for required in metadata.get_all('Requires-Dist',[]):
            match=re.match(r'([A-Za-z0-9_-]+)(?:\[[^]]+\])?\s*==\s*([^; ,]+)',required)
            if not match: continue
            package,version=match.groups(); package=package.lower().replace('_','-')
            if package.startswith(('torch','nvidia','triton')): continue
            for candidate in wheels:
                parts=candidate.name.split('-')
                if parts[0].lower().replace('_','-')==package and parts[1]==version: chosen.add(candidate)
    return [str(p) for p in sorted(chosen)]


def status(stage, state, **kwargs):
    row = dict(stage=stage, state=state, unix_time=time.time(), **kwargs)
    STAGES.append(row)
    STATE.write_text(json.dumps(STAGES, indent=2))
    print(json.dumps(row), flush=True)


def run(stage, argv, env, cwd=None):
    if shutil.disk_usage(ROOT).free < 35 * 1024**3:
        raise RuntimeError('Less than 35 GiB free; no cleanup of old experiments allowed')
    status(stage, 'running')
    p = subprocess.run(argv, env=env, cwd=cwd, check=False)
    if p.returncode:
        status(stage, 'failed', returncode=p.returncode)
        raise RuntimeError(stage)
    status(stage, 'complete')


def download_policy():
    out = ROOT / 'assets' / 'go2_rough.pt'
    url = ('https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/'
           'Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Rough-Unitree-Go2-v0/checkpoint.pt')
    if not out.exists():
        with urllib.request.urlopen(url, timeout=120) as r, out.with_suffix('.partial').open('wb') as f:
            shutil.copyfileobj(r, f)
        out.with_suffix('.partial').replace(out)
    record = dict(url=url, path=str(out), bytes=out.stat().st_size,
                  sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    (ROOT / 'assets' / 'policy_manifest.json').write_text(json.dumps(record, indent=2))
    return record


def main():
    for name in ('assets', 'tmp', 'conda-pkgs', 'logs', 'wheels'):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CONDA_PKGS_DIRS=str(ROOT/'conda-pkgs'), TMPDIR=str(ROOT/'tmp'),
               PIP_DISABLE_PIP_VERSION_CHECK='1', OMNI_KIT_ACCEPT_EULA='YES',
               ACCEPT_EULA='Y', PYTHONUNBUFFERED='1', PIP_INDEX_URL='https://pypi.tuna.tsinghua.edu.cn/simple',
               PIP_FIND_LINKS=str(ROOT/'wheels'))
    constraints=ROOT/'bootstrap-constraints.txt'
    constraints.write_text('torch==2.7.0+cu128\ntorchvision==0.22.0+cu128\npydantic==2.11.7\nanyio==4.8.0\n')
    env['PIP_CONSTRAINT']=str(constraints)
    prefix = ROOT / 'env'
    python = prefix / 'bin/python'
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(download_policy)
        if not python.exists():
            run('python311', [str(RUNTIME/'miniforge/bin/conda'), 'create', '-y', '-p', str(prefix),
                              '--override-channels', '-c', 'conda-forge', 'python=3.11', 'pip'], env)
        env.update(CONDA_PREFIX=str(prefix), PATH=str(prefix/'bin')+':'+env.get('PATH',''))
        run('torch_cu128', [str(python), '-m', 'pip', 'install', '--no-cache-dir', 'torch==2.7.0+cu128',
                      'torchvision==0.22.0+cu128', '--index-url', 'https://download.pytorch.org/whl/cu128'], env)
        run('isaac_sim_510', [str(python), '-m', 'pip', 'install', '--no-cache-dir',
                             *pinned_local_wheels(),
                             'isaacsim[all,extscache]==5.1.0', '--extra-index-url', 'https://pypi.nvidia.com'], env)
        lab = ROOT/'IsaacLab'
        if not (lab/'.git').is_dir():
            run('isaaclab_source', ['git', 'clone', '--depth', '1', '--branch', 'v2.3.1',
                                    'https://github.com/isaac-sim/IsaacLab.git', str(lab)], env)
        run('isaaclab_install', ['bash', str(lab/'isaaclab.sh'), '--install', 'rsl_rl'], env, str(lab))
        run('project_dependencies', [str(python), '-m', 'pip', 'install', '--no-cache-dir',
                                    'numpy<2', 'scipy', 'shapely>=2', 'PyYAML', 'requests',
                                    'pytest', 'matplotlib', 'open3d==0.19.0', 'imageio[ffmpeg]'], env)
        status('go2_policy', 'complete', **future.result())
    freeze=subprocess.run([str(python),'-m','pip','freeze'],capture_output=True,text=True,check=True,env=env)
    (ROOT/'environment-lock.txt').write_text(freeze.stdout)
    status('bootstrap', 'complete')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('bootstrap', 'failed', error=repr(exc))
        raise
