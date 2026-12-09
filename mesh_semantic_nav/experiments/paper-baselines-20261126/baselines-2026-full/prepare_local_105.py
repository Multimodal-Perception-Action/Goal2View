"""Materialize the transferred frozen inputs in a private local runtime cache."""
import hashlib,json,os,shutil,tarfile,time
from pathlib import Path
shared=Path('/storage/users/zejian/dualstance-review-20261201-105')
cached=Path('/amax/zejian/dualstance-review-20261201-105-cache')
cached.mkdir(parents=True,exist_ok=True)
while not (shared/'transfer105-inputs.sha256').exists():time.sleep(5)
shutil.copyfile(shared/'transfer105-inputs.tar',cached/'transfer105-inputs.tar')
digest=hashlib.sha256((cached/'transfer105-inputs.tar').read_bytes()).hexdigest()
assert digest==(shared/'transfer105-inputs.sha256').read_text().split()[0]
print('ARCHIVE_HASH_OK',digest,flush=True)
with tarfile.open(cached/'transfer105-inputs.tar') as tar:
    for member in tar.getmembers():
        assert not member.name.startswith('/') and '..' not in Path(member.name).parts
    tar.extractall(cached)
print('EXTRACTED',flush=True)
(cached/'runtime/env').mkdir(exist_ok=True)
alias=Path('/amax/zejian/dualstance-review-20261201')
assert alias.is_symlink() and alias.readlink()==shared/'task',('Unexpected task alias',alias)
alias.unlink();alias.symlink_to(cached/'task',target_is_directory=True)
full=cached/'task/baselines-2026-full'
for name in ['results','logs']:
    target=shared/name;target.mkdir(exist_ok=True)
    assert not (full/name).exists()
    (full/name).symlink_to(target,target_is_directory=True)
(full/'controls').mkdir(exist_ok=True)
protocol=json.loads((full/'frozen-native-protocol.json').read_text())
checked={}
original=Path('/amax/zejian/dualstance-review-20261201')
for spec in protocol['methods'].values():
    for filename,expected in spec['file_sha256'].items():
        p=Path(filename)
        if p.is_relative_to(original):
            actual=hashlib.sha256(p.read_bytes()).hexdigest();assert actual==expected,filename
            checked[filename]=actual
(shared/'staging-audit.json').write_text(json.dumps(dict(status='passed',archive_sha256=digest,unchanged_files=checked),indent=2))
print('LOCAL_STAGING_COMPLETE',len(checked),flush=True)
