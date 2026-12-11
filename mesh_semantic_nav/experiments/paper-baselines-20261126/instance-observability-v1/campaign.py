"""Freeze one category-agnostic policy and a recovery-only ablation before viewing scores."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent;e=root.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def protocol():
    sources=['run_building.py','station_policy.py','observability.py','campaign.py']
    hashes={s:sha(root/s) for s in sources}
    tasks={}
    for ds in ['hssd','mp3d']:
        f=json.loads((e/'known-mesh-external-v1'/('freeze-'+ds+'.json')).read_bytes())
        tasks[ds]={k:f[k] for k in ['pilot','full']}
    p=dict(methods=['recovery','views_recovery'],tasks=tasks,sources=hashes,
        policy_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
        endpoint='original Habitat VIEW_POINTS and STOP; strict < 0.1 m; 500 steps',
        target='one common implementation for both datasets; MP3D numerator >1940, report SPL, retained 172 and HSSD',
        eval_use='previously inspected validation buildings, no official viewpoints or task IDs as policy input')
    name=root/'protocol.json'
    if name.exists():assert json.loads(name.read_bytes())==p
    else:name.write_text(json.dumps(p,indent=2))
    return p
def main():
    p=protocol()
    for stage in ['pilot','full']:
        protocol();logs=root/'logs'/stage;logs.mkdir(parents=True,exist_ok=True)
        jobs=sorted([(d,s) for d,t in p['tasks'].items() for s in t[stage]],key=lambda j:-len(p['tasks'][j[0]][stage][j[1]]))
        def work(job):
            d,s=job
            with (logs/(d+'-'+s+'.log')).open('a') as h:
                proc=subprocess.run(['nice','-n','8','bash',e/'mp3d-objectnav-transfer-v1/stage.sh',root/'run_building.py',stage,d,s],stdout=h,stderr=subprocess.STDOUT)
            print(stage,d,s,proc.returncode,flush=True);return proc.returncode
        with ThreadPoolExecutor(max_workers=14) as pool:codes=list(pool.map(work,jobs))
        if any(codes):raise RuntimeError(codes)
        subprocess.run([sys.executable,root/'evaluate_results.py',stage],check=True)
if __name__=='__main__':main()
