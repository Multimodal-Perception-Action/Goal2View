"""Use HOV-SG's published Voronoi graph, with collision-checked local grid connections."""
import ast
import hashlib
import os
from pathlib import Path
import tempfile
from functools import lru_cache
import cv2
import networkx as nx
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import Voronoi, cKDTree, QhullError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from dual_map.hssd_policy import DualMapPolicy

SOURCE=Path("/amax/lijingxuan/glmap-runtime/hovsg-reproduction-20261110/repo/hovsg/graph/navigation_graph.py")
from types import SimpleNamespace

@lru_cache(None)
def upstream():
    # The author module imports GUI and rendering packages unused by this method.
    # Compile its unchanged function body with the original call-time dependencies.
    code=SOURCE.read_bytes()
    tree=ast.parse(code)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="NavigationGraph")
    func=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="get_voronoi_graph")
    env=dict(np=np,nx=nx,cv2=cv2,os=os,binary_erosion=binary_erosion,Voronoi=Voronoi)
    exec(compile(ast.Module(body=[func],type_ignores=[]),str(SOURCE),"exec"),env)
    return env[func.name]

def segments(free,a,b):
    """Vectorized supercover checks, with an extra orthogonal check on diagonal steps."""
    free=np.asarray(free,dtype=bool)
    a=np.asarray(a,int).reshape(-1,2);b=np.asarray(b,int).reshape(-1,2)
    valid=np.ones(len(a),bool)
    if not len(a):return valid
    count=np.maximum(abs(a-b).max(1),1)
    prev=a
    for i in range(int(count.max())+1):
        u=np.minimum(i/count,1.)[:,None]; p=np.rint(a+(b-a)*u).astype(int)
        valid &= free[p[:,0],p[:,1]] & free[p[:,0],prev[:,1]] & free[prev[:,0],p[:,1]]
        prev=p
    return valid

@lru_cache(maxsize=8)
def skeleton(shape,packed):
    free=np.unpackbits(np.frombuffer(packed,np.uint8),count=int(np.prod(shape))).reshape(shape).astype(np.uint8)
    if free.sum()<5:return np.empty((0,2),int),np.empty((0,2),int)
    maker=SimpleNamespace(cell_size=.05,pcd_min=[0.,0.,0.])
    with tempfile.TemporaryDirectory() as tmp:
        try: graph=upstream()(maker,free,np.zeros((*shape,3),np.uint8),tmp,"floor","nav")
        except QhullError: return np.empty((0,2),int),np.empty((0,2),int)
    if not graph.number_of_edges(): return np.empty((0,2),int),np.empty((0,2),int)
    vertices=np.asarray([[a[:2],b[:2]] for a,b in graph.edges],int)
    verts,inv=np.unique(vertices.reshape(-1,2),axis=0,return_inverse=True)
    edges=inv.reshape(-1,2)
    return verts,edges[(edges[:,0]!=edges[:,1]) & segments(free,verts[edges[:,0]],verts[edges[:,1]])]

def draw_line(a,b):
    return np.rint(np.linspace(a,b,max(1,int(abs(a-b).max()))+1)).astype(int)

class VoronoiPolicy(DualMapPolicy):
    def plan(self,p):
        start=np.array(self.rc(p[[0,2]]))
        free=self.free & ~self.banned
        if not self.is_cell(start):return False
        if not free[tuple(start)]:
            near=np.argwhere(free[max(0,start[0]-2):start[0]+3,max(0,start[1]-2):start[1]+3])+np.maximum(0,start-2)
            for cell in sorted(near,key=lambda c: np.linalg.norm(self.cells(c)-p[[0,2]])):
                xz=self.cells(cell); candidate=np.array([xz[0],p[1],xz[1]])
                if np.linalg.norm(self.try_step(p,candidate)[[0,2]]-xz)<.035:
                    start=cell;break
            else:return False
        targets=np.argwhere(self.target & free)
        if not len(targets):return False
        radius=1.5/self.res
        # Source Voronoi is built on the frozen free layer. Temporary bans invalidate edges and connectors.
        nodes,edges=skeleton(self.free.shape,np.packbits(self.free).tobytes())
        delta=targets-start; direct=np.flatnonzero(np.linalg.norm(delta,axis=1)<=radius)
        direct=direct[segments(free,np.repeat(start[None],len(direct),axis=0),targets[direct])]
        route=None;best=np.inf; used=False
        if len(direct):
            i=direct[np.argmin(np.linalg.norm(delta[direct],axis=1))]
            best=np.linalg.norm(delta[i]);route=[start,targets[i]]
        if len(edges):
            if self.banned.any():edges=edges[segments(free,nodes[edges[:,0]],nodes[edges[:,1]])]
            dist=np.linalg.norm(nodes-start,axis=1); ids=np.flatnonzero(dist<=radius)
            ids=ids[segments(free,np.repeat(start[None],len(ids),axis=0),nodes[ids])]
            if len(ids):
                src=len(nodes); a,b=edges.T; weight=np.linalg.norm(nodes[a]-nodes[b],axis=1)
                matrix=coo_matrix((np.r_[weight,weight,np.maximum(dist[ids],1e-8)],
                    (np.r_[a,b,np.full(len(ids),src)],np.r_[b,a,ids])),shape=(src+1,src+1)).tocsr()
                costs,parent=dijkstra(matrix,indices=src,return_predecessors=True)
                tree=cKDTree(targets)
                gap,order=tree.query(nodes,k=[1,2,3,4],distance_upper_bound=radius+.00001)
                vi,ki=np.nonzero(np.isfinite(gap) & (costs[:-1,None]+gap<best))
                if len(vi):
                    ti=order[vi,ki]; ok=segments(free,nodes[vi],targets[ti])
                    if ok.any():
                        choices=np.flatnonzero(ok); j=choices[np.argmin(costs[vi[ok]]+gap[vi[ok],ki[ok]])]
                        n=vi[j]; chain=[]
                        while n!=src:
                            chain.append(nodes[n]);n=parent[n]
                        route=[start,*chain[::-1],targets[ti[j]]];used=len(chain)>=2
        if route is None:return False
        parts=[draw_line(a,b)[1:] for a,b in zip(route,route[1:])]
        self.route=self.cells(np.vstack([start[None],*parts]));self.route_i=0;self.plans+=1
        self.trace.append(dict(plan=self.plans,skeleton=used,graph_edges=len(edges),endpoint_rc=route[-1].tolist()))
        return True
