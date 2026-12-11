"""Copy unchanged policy inputs to the user-authorized shared workspace for 105."""
import hashlib,json,shutil,time
from pathlib import Path

source=Path('/amax/zejian/dualstance-review-20261201')
dest=Path('/storage/users/zejian/dualstance-review-20261201-105')
task=dest/'task';task.mkdir(parents=True,exist_ok=True)
runtime=Path('/amax/lijingxuan/glmap-runtime/hssd-paired-20261126')
ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git')
def copy(a,b):
    print('COPY',a,'TO',b,flush=True)
    if a.is_dir():shutil.copytree(a,b,symlinks=True,ignore=ignore,dirs_exist_ok=True)
    else:b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a,b)
    print('COPIED',b,flush=True)

for name in ['baselines-2026','baselines-2026-full']:
    origin=source/name;out=task/name;out.mkdir(exist_ok=True)
    for pattern in ['*.py','*.json','*.pkl']:
        for p in origin.glob(pattern):
            if p.name not in ['campaign-status.json','postprocess-status.json']:
                copy(p,out/p.name)
    if name=='baselines-2026':
        for folder in ['deps','sources','weights','controls']:copy(origin/folder,out/folder)
    else:
        for folder in ['deps','sources','weights']:
            p=out/folder
            if not p.is_symlink():p.symlink_to('../baselines-2026/'+folder,target_is_directory=True)
        copy(origin/'runtime',out/'runtime')
        copy(origin/'controls',out/'reference-controls')
        (out/'controls').mkdir(exist_ok=True);(out/'logs').mkdir(exist_ok=True)
for rel in ['sim025','src/habitat-lab-0.2.5']:
    copy(runtime/rel,dest/'runtime/hssd-paired-20261126'/rel)
(dest/'runtime/env').mkdir(exist_ok=True)
original=json.loads((source/'baselines-2026-full/frozen-native-protocol.json').read_text())
checked={}
for spec in original['methods'].values():
    for filename,digest in spec['file_sha256'].items():
        p=Path(filename)
        if p.is_relative_to(source):
            target=task/p.relative_to(source)
            actual=hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual==digest,(filename,'copied hash mismatch')
            checked[str(target)]=actual
(dest/'staging-audit.json').write_text(json.dumps(dict(status='passed',unchanged_files=checked),indent=2))
print('STAGING_COMPLETE',len(checked),flush=True)
