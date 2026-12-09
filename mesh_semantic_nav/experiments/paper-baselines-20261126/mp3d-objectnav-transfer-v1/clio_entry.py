"""Rebind the pinned Clio driver to MP3D task classes; keep its implementation and dependencies."""
from pathlib import Path
D=Path(__file__).resolve().parent
src=D.parent/'clio-batch/hssd_clio.py'
code=src.read_text()
for before,after in [('ROOT = Path(__file__).resolve().parent','ROOT = Path('+repr(str(src.parent))+')'),
                     ('ROOT.parent/"frozen/freeze.json"','Path('+repr(str(D/'frozen/freeze.json'))+')'),
                     ('HSSD oracle instance masks','MP3D annotated instance masks')]:
    assert code.count(before)==1;code=code.replace(before,after)
entry='''if __name__ == "__main__":
    import fcntl
    task_scene=sys.argv[-1]
    task_out=Path(sys.argv[-2])
    task_out.mkdir(exist_ok=True,parents=True)
    with (task_out/(task_scene+".lock")).open("a") as task_lock:
        fcntl.flock(task_lock,fcntl.LOCK_EX)
        if not (task_out/task_scene/"result.json").is_file():
            main()
'''
tail='if __name__ == "__main__":\n    main()'
assert code.count(tail)==1;code=code.replace(tail,entry)
target=D/'clio-batch/hssd_clio.py';tmp=target.with_suffix('.tmp');tmp.write_text(code);tmp.replace(target)

