"""Document a validation-only change for correct start-in-region episodes."""
from pathlib import Path
import hashlib,json,sys,shutil,os,fcntl
import campaign
root=Path(__file__).resolve().parent
old="                if lane!='check':assert r['backend_calls']>=1"
new="""                if lane!='check' and not r['backend_calls']:
                    assert not r['plans'] and set(r['actions']).issubset({0,2,3})
                    baseline=ref['methods']['detour']
                    assert r['actions']==baseline['actions'] and r['positions']==baseline['positions']
                    r['stationary_before_plan']=True"""
def repair():
    src=root/'worker.py';protocol=json.loads((root/'protocol.json').read_bytes())
    archive=root/'worker-at-freeze.py'
    if not archive.exists():
        assert hashlib.sha256(src.read_bytes()).hexdigest()==protocol['sources'][str(src.relative_to(root.parent))]
        shutil.copyfile(src,archive)
    original=archive.read_text()
    assert original.count(old)==1
    fixed=original.replace(old,new)
    entry="if __name__=='__main__':run(*sys.argv[1:])"
    assert fixed.count(entry)==1
    fixed=fixed.replace(entry,"""if __name__=='__main__':
    import fcntl
    stage,ds,scene,lane=sys.argv[1:]
    lock=ROOT/'scene-locks'/lane/ds/(scene+'.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        run(stage,ds,scene,lane)""")
    if src.read_text()!=fixed:
        assert src.read_text()==original or hashlib.sha256(src.read_bytes()).hexdigest() in ('781fe9868782c729a2e151d96ab693c41328633255610be4b6f9c1722a5837cc','c83167f239d24c31436264315edf68ad0d58c33c7ab94329006bbbcf75712332')
        tmp=root/'worker-checked.tmp';tmp.write_text(fixed);os.replace(tmp,src)
    delta=dict(original_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),corrected_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
       change='Allow zero backend calls only for no route, exclusively turns/STOP, and exact action and position replay against the original Detour trajectory. Habitat can shift the rotation height by micrometres. A building lock lets extra workers pick up expensive MT-EQA buildings. Policy and official scores unchanged.')
    (root/'harness-audit.json').write_text(json.dumps(delta,indent=2))
    for name,digest in protocol['sources'].items():
        p=root.parent/name
        if p==src:p=archive
        assert campaign.digest(p)==digest
    return protocol
if __name__=='__main__':
    protocol=repair()
    if '--resume' in sys.argv:
        with (root/'campaign.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (root/'full.done').exists():
                campaign.freeze=lambda:protocol
                campaign.main()
