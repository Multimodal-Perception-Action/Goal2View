"""CPU speedup with native Habitat scoring. Gate on paired real trajectories."""
from pathlib import Path
import ctypes as ct
import numpy as np
D=Path(__file__).resolve().parent
lib=ct.CDLL(str(D/'dijkstra.so'))
ptr=np.ctypeslib.ndpointer
lib.solve.argtypes=[ct.c_int,ct.c_int,ptr(np.uint8,flags='C'),ptr(np.uint8,flags='C'),ct.c_int,ptr(np.float64,flags='C'),ptr(np.int32,flags='C')]
def multi(free,goals,start):
    h,w=free.shape
    dist=np.empty((h,w));parent=np.empty((h,w),'i4')
    if not lib.solve(h,w,np.ascontiguousarray(free,'u1'),np.ascontiguousarray(goals,'u1'),int(start[0])*w+int(start[1]),dist,parent):return None,[],dist
    path=[tuple(start)]
    while parent[path[-1]]>=0:path.append(divmod(int(parent[path[-1]]),w))
    return path[-1],path,dist
def check():
    from dual_map.upstream.planning import multi_source_goals
    rng=np.random.default_rng(187)
    for i in range(200):
        f=rng.random((38,41))>.22;g=rng.random(f.shape)<.015
        start=(int(rng.integers(len(f))),int(rng.integers(f.shape[1])))
        a,b,c=multi_source_goals(f,g,start);x,y,z=multi(f,g,start)
        assert a==x and b==y and np.array_equal(c,z),i
    print('200 exact goal, path and distance comparisons passed')
if __name__=='__main__':check()

