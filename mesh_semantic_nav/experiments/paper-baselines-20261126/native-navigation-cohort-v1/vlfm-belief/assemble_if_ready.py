from pathlib import Path
import hashlib,os,time
from datetime import datetime
W=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/vlfm-belief/weights")
base=W/"eva_vit_g.pth.mirror-parts";alt=W/"relay";out=W/"eva_vit_g.pth"
size=2025249237;unit=8<<20;deficit=[]
while not out.is_file():
 paths=[]
 deficit=[]
 for i in range((size+unit-1)//unit):
  p=base/str(i)
  a=alt/str(i)
  size_i=min(unit,size-i*unit)
  if (alt/(str(i)+".ready")).is_file() and a.is_file() and a.stat().st_size>=size_i: paths.append(a)
  elif p.is_file() and p.stat().st_size==size_i:paths.append(p)
  else:deficit.append(i)
 print(datetime.now().isoformat(),len(paths),"missing",deficit[:17],flush=True)
 if deficit:time.sleep(15);continue
 dst=W/"eva_vit_g.pth.relay-assembled";h=hashlib.sha256()
 with dst.open("wb") as f:
  for i,p in enumerate(paths):
   with p.open("rb") as source:
    data=source.read(min(unit,size-i*unit))
   f.write(data);h.update(data)
 if h.hexdigest()=="99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f":
  dst.replace(out);print("VERIFIED",h.hexdigest(),flush=True);break
 print("in-flight file changed; retry",flush=True)
 time.sleep(20)
