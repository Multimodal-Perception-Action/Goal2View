"""Reuse the immutable task and scorer, isolating all aligned-mask maps and outputs."""
import fcntl,sys,os
from pathlib import Path
import episode_eval as native
D=native.D;A=D/'aligned-v2';native.D=A
def main():
    m,phase,s=sys.argv[1:4]
    assert m in ('conceptgraphs','ovsg','clio')
    folder=A/'locks';folder.mkdir(exist_ok=True)
    tag='audit' if os.environ.get('MP3D_AUDIT')=='1' else 'run'
    with (folder/f'{m}-{s}-{tag}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);native.evaluate(m,phase,s)
if __name__=='__main__':main()

