"""Download public GCS ranges locally and relay verified-length assets over SSH to the experiment host."""
import concurrent.futures
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request

N="/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/vlfm-belief/weights"
P="/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/native-navigation-cohort-v1/vlfm-belief"
H="lijingxuan@10.28.0.106"
url="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth"
folder=pathlib.Path(__file__).parent/"public-range-cache"
folder.mkdir(exist_ok=True)
chunk=8<<20
size=2025249237
def transfer(i):
 a=i*chunk;b=min((i+1)*chunk,size)-1
 part=folder/str(i)
 if not part.exists() or part.stat().st_size!=b-a+1:
    for n in range(3):
      try:
       with urllib.request.urlopen(urllib.request.Request(url+"?rangeRelay="+str(i),headers={"Range":f"bytes={a}-{b}"}),timeout=20) as r:
        assert r.status==206 and r.headers["Content-Range"]==f"bytes {a}-{b}/{size}"
        with part.open("wb") as f:shutil.copyfileobj(r,f,length=262144)
       assert part.stat().st_size==b-a+1
       break
      except OSError:
       if n==2:raise
 subprocess.run(["scp","-q",str(part),H+":"+N+"/relay/"+str(i)],check=True)
 subprocess.run(["ssh","-o","BatchMode=yes",H,"python3 "+P+"/attach_range.py "+str(i)],check=True)
 return i
indices=[int(i) for i in sys.argv[1:]] if len(sys.argv)>1 else list(range(140,242))
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 for i in pool.map(transfer,indices):
  print("uploaded",i,flush=True)
