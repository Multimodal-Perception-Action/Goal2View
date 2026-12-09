"""Release the frozen full run after the small run completes its original-scoring checks."""
from pathlib import Path
import hashlib,os,json,time,subprocess,sys
r=Path(__file__).resolve().parent
pid=int(sys.argv[1])
while Path('/proc',str(pid),'cmdline').is_file():
    try: cmd=Path('/proc',str(pid),'cmdline').read_bytes()
    except FileNotFoundError: break
    if b'launch.py' not in cmd:break
    time.sleep(8)
os.chdir(r)
subprocess.run(['sha256sum','-c','policy-frozen.sha256'],check=True)
subprocess.run([sys.executable,'readout.py','pilot'],check=True)
subprocess.run([sys.executable,'launch.py','full'],check=True)
subprocess.run([sys.executable,'readout.py','full'],check=True)
