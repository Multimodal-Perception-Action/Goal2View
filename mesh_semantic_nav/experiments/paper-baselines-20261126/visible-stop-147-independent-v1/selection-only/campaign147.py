"""Run the same real simulator and scoring harness at both stages in a separate directory."""
import hashlib,os,subprocess,sys,json,shutil
from pathlib import Path
r=Path(__file__).resolve().parent; base=r.parent
sys.path.insert(0,str(base))
mode=sys.argv[1]
if mode=='scene':
    import eval147
    from selection147 import SelectionOnly
    eval147.RevisedNavigator=SelectionOnly
    eval147.ROOT=r
    eval147.run(*sys.argv[2:])
elif mode=='score':
    import readout
    readout.r=r;readout.o=r/'results';readout.o.mkdir(exist_ok=True)
    print(readout.summary(*sys.argv[2:]),flush=True)
elif mode=='all':
    from concurrent.futures import ThreadPoolExecutor
    os.chdir(r);src=base/'freeze.json';freeze=r/'freeze.json'
    if not freeze.exists():shutil.copyfile(src,freeze)
    assert freeze.read_bytes()==src.read_bytes()
    files=[base/'eval147.py',base/'quality147.py',r/'selection147.py',Path(__file__),freeze]
    digests={str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    lock=r/'frozen-policy.json'
    if lock.exists():assert json.loads(lock.read_bytes())==digests
    else:lock.write_text(json.dumps(digests,indent=2))
    f=json.loads(freeze.read_bytes())
    for stage in ['pilot','full']:
        assert all(hashlib.sha256(p.read_bytes()).hexdigest()==digests[str(p.relative_to(base))] for p in files)
        logs=r/'logs'/stage;logs.mkdir(parents=True,exist_ok=True)
        jobs=sorted([(ds,s) for ds,keys in f[stage].items() for s in set(k.split('/')[0] for k in keys)],key=lambda j:-sum(k.startswith(j[1]+'/') for k in f[stage][j[0]]))
        def work(job):
            ds,s=job
            with (logs/(s+'.log')).open('a') as h:
                p=subprocess.run(['nice','-n','7','bash',base.parent/'mp3d-objectnav-transfer-v1/stage.sh',__file__,'scene',stage,ds,s],stdout=h,stderr=subprocess.STDOUT)
            print(stage,ds,s,p.returncode,flush=True);return p.returncode
        with ThreadPoolExecutor(max_workers=14) as pool:codes=list(pool.map(work,jobs))
        assert not any(codes),codes
        subprocess.run([sys.executable,__file__,'score',stage],check=True)
