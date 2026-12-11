import os,sys
from pathlib import Path
N=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/vlfm-belief/weights")
idx=int(sys.argv[1]); assert 0<=idx<242
chunk=N/"relay"/str(idx); dest=N/"eva_vit_g.pth.mirror-parts"/str(idx)
required=min(8<<20,2025249237-(8<<20)*idx)
assert chunk.stat().st_size>=required
(N/"relay"/(str(idx)+".ready")).touch()
