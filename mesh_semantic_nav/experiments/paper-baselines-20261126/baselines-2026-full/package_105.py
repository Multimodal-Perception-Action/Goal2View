"""Package local inputs once to avoid per-file writes across the shared NAS."""
import hashlib,json,shutil,tarfile
from pathlib import Path
source=Path('/amax/zejian/dualstance-review-20261201')
full=source/'baselines-2026-full'
dest=Path('/storage/users/zejian/dualstance-review-20261201-105')
archive=full/'transfer105-inputs.tar'
def keep(info):
    return None if any(p in ['.git','__pycache__'] for p in Path(info.name).parts) or info.name.endswith('.pyc') else info
with tarfile.open(archive.with_suffix('.tmp'),'w') as tar:
    for name in ['baselines-2026','baselines-2026-full']:
        origin=source/name
        for pattern in ['*.py','*.json','*.pkl']:
            for p in origin.glob(pattern):
                if p.name not in ['campaign-status.json','postprocess-status.json']:
                    tar.add(p,arcname='task/'+name+'/'+p.name,filter=keep)
        for folder in (['deps','sources','weights','controls'] if name=='baselines-2026' else ['deps','sources','weights','runtime','controls']):
            target='reference-controls' if name=='baselines-2026-full' and folder=='controls' else folder
            print('PACK',name,folder,flush=True)
            tar.add(origin/folder,arcname='task/'+name+'/'+target,filter=keep)
    runtime=Path('/amax/lijingxuan/glmap-runtime/hssd-paired-20261126')
    for rel in ['sim025','src/habitat-lab-0.2.5']:
        print('PACK_RUNTIME',rel,flush=True)
        tar.add(runtime/rel,arcname='runtime/hssd-paired-20261126/'+rel,filter=keep)
archive.with_suffix('.tmp').replace(archive)
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
print('ARCHIVE_READY',archive.stat().st_size,digest,flush=True)
shutil.copyfile(archive,dest/'transfer105-inputs.tar.tmp')
(dest/'transfer105-inputs.tar.tmp').replace(dest/'transfer105-inputs.tar')
(dest/'transfer105-inputs.sha256').write_text(digest+'  transfer105-inputs.tar\n')
print('TRANSFER_READY',flush=True)
