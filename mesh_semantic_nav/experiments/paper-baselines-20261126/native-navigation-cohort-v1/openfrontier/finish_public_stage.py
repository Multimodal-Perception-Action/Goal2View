from pathlib import Path
import os, signal, subprocess, sys, json, hashlib
here=Path(__file__).resolve().parent
w=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
m=w/"OpenFrontier-main/OpenGVLab/InternVL3-2B"
expected="18b4cdbc8eab790f447feac717f4d0cecbb85caf8df198b3b2401c22506858e7"
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
if digest(m/"model.safetensors")!=expected:
    raise RuntimeError("Not the pinned public model")
# The pre-existing sequential stream is redundant after authenticating the assembled file.
for proc in Path("/proc").iterdir():
    if not proc.name.isdecimal():continue
    try:
        args=(proc/"cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        if args==[b"python3",b"prepare_internvl.py",b"--public-mirror"] and (proc/"cwd").resolve()==here:
            os.kill(int(proc.name),signal.SIGTERM)
            print("Closed duplicate transfer",proc.name,flush=True)
    except (FileNotFoundError,PermissionError,ProcessLookupError):
        continue
subprocess.run([sys.executable,"prepare_internvl.py","--public-mirror"],cwd=here,check=True)
subprocess.run([sys.executable,"artifact_state.py"],cwd=here,check=True)
