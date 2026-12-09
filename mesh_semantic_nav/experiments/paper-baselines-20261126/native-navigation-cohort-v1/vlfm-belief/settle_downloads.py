"""After checksum verification, end only this lane's redundant download attempts for that object."""
import hashlib,os,signal,time
from pathlib import Path
P=Path(__file__).resolve().parent
W=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/vlfm-belief/weights")
expected={"eva_vit_g.pth":"99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f",
"blip2_pretrained.pth":"f31f96e4a97ce9ac7a140ea1961b8a871822ae1cd0a23f0f1122fbefd70db9f0"}
checked=set()
while len(checked)<len(expected):
 for name,sha in expected.items():
  ready=W/name
  if name in checked or not ready.is_file():continue
  h=hashlib.sha256()
  with ready.open("rb") as infile:
   for b in iter(lambda:infile.read(8<<20),b""):h.update(b)
  if h.hexdigest()!=sha:raise RuntimeError("Incorrect file for "+name)
  for p in Path("/proc").glob("[0-9]*"):
   try:
    if p.stat().st_uid!=os.getuid():continue
    cmd=(p/"cmdline").read_bytes().decode().strip("\0").split("\0")
    if not cmd:continue
    # Restrict exact script paths and complete argument tuples to our own run.
    py_owned=len(cmd)==4 and Path(cmd[0]).name.startswith("python") and cmd[1] in [str(P/x) for x in ("fast_assets.py","mirror_weight.py","fast_mirror.py")] and cmd[2:]==[name,str(W)]
    # Only a curl holding the known lane-specific output descriptor is eligible.
    curl_owned=Path(cmd[0]).name=="curl" and str(W/(name+".partial")) in cmd and any(a.endswith("/BLIP2/"+name) for a in cmd)
    if py_owned or curl_owned:
     print("verified; ending lane duplicate transfer",name,p.name,flush=True)
     os.kill(int(p.name),signal.SIGTERM)
   except (PermissionError,FileNotFoundError,ProcessLookupError,UnicodeError):pass
  checked.add(name)
 if len(checked)<len(expected):time.sleep(30)
