"""Independent proposals from instance triangles and the unrestricted navigation surface."""
import io
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import habitat_sim as hs
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent
E = ROOT.parent
sys.path.insert(0,str(E/"known-mesh-external-v1"/"mapg_component"))
from common import atomic, seed
from endpoints import EndpointMap
from score import engine


def route(pf, start, end):
    path=hs.ShortestPath()
    path.requested_start=np.asarray(start,"f4")
    path.requested_end=np.asarray(end,"f4")
    if pf.find_path(path) and math.isfinite(path.geodesic_distance):
        return float(path.geodesic_distance),np.asarray(path.points)
    return None


class Station:
    def __init__(self,method,ds,scene,pf,maps,camera,geom):
        self.method,self.ds,self.scene,self.pf=method,ds,scene,pf
        self.rays,self.vertices,self.faces=geom
        self.camera=camera
        self.surface=SimpleNamespace(camera=camera,rays=self.rays)
        order=np.argsort(self.rays.owners,kind="stable")
        owners,counts=np.unique(self.rays.owners[order],return_counts=True)
        self.tris=dict(zip(owners,np.split(order,np.cumsum(counts)[:-1])))
        self.categories={}
        for ent in json.loads((maps/(scene+'.json')).read_bytes())['entities']:
            self.categories.setdefault(ent['category'],set()).add(int(ent['node_id']))
        self.boxes={};self.samples={};self.proposals={}
        if method=='hovsg':
            # Only the author's geometric skeleton is reused. Its constructor reads
            # walkable triangles, never instances, endpoints or evaluation viewpoints.
            with np.load(E/'pool-planner-cross-v1'/'skeletons'/ds/(scene+'.npz')) as f:
                self.nodes=f['nodes']; edges=f['edges']; weights=f['weights']
            self.graph=coo_matrix((np.r_[weights,weights],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(self.nodes),)*2).tocsr()
            self.tree=cKDTree(self.nodes) if len(self.nodes) else None

    def box(self,oid):
        if oid not in self.boxes:
            tri=self.vertices[self.faces[self.tris[oid]]]
            lo,hi=tri.min((0,1)),tri.max((0,1))
            self.boxes[oid]=lo,hi,(lo+hi)/2
        return self.boxes[oid]

    def ground(self,xz,oid,island):
        lo,hi,center=self.box(oid)
        # Probe plausible standing heights near the target; horizontal query is
        # method-generated. No object-footprint band, goal masks or visibility filter.
        res=[]
        for y in (lo[1],center[1]-self.camera[0],hi[1]-self.camera[0]):
            q=self.pf.snap_point(np.array([xz[0],y,xz[1]],'f4'),island)
            if np.isfinite(q).all() and np.linalg.norm(q[[0,2]]-xz)<=.28 and lo[1]-2.5<=q[1]<=hi[1]+.25 and self.pf.get_island(q)==island:
                if all(np.linalg.norm(q-a)>.04 for a in res):res.append(q)
        return res

    def mapg(self,oid,island):
        lo,hi,center=self.box(oid)
        offers={}
        # Author point-guess construction marginalised over the unspecified bearing.
        for dy in (0.,-.55,.55):
            for i in range(72):
                theta=2*np.pi*i/72
                radius=math.sqrt(1.-dy*dy)
                pred=center+np.array([radius*math.cos(theta),dy,radius*math.sin(theta)])
                q=self.pf.snap_point(pred.astype('f4'),island)
                if np.isfinite(q).all() and self.pf.get_island(q)==island and np.linalg.norm(q-pred)<=2.:
                    offers[q.tobytes()]=q
        if not offers:return None
        dims=(hi-lo).tolist(); k=dict(theta=0.,phi=0.,kappa=0.)
        # Positions may tie by symmetry; preserve all maximum-density destinations.
        scores=[engine.score_point(q,center,k,1.,dims) for q in offers.values()]
        best=max(scores)
        pts=[p.tolist() for p,z in zip(offers.values(),scores) if abs(z-best)<=1.e-7]
        return dict(points=pts,quality=best,tested=len(offers))

    def surface_samples(self,oid):
        if oid not in self.samples:
            tri=self.vertices[self.faces[self.tris[oid]]]
            area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).astype(float)
            if area.sum()==0: return None
            rng=np.random.default_rng(seed(self.scene+'/surface/'+str(oid)))
            tri=tri[rng.choice(len(tri),1536,p=area/area.sum())]
            u=np.sqrt(rng.random((len(tri),1))); v=rng.random((len(tri),1))
            pts=tri[:,0]*(1-u)+tri[:,1]*u*(1-v)+tri[:,2]*u*v
            ids=[0];d=np.full(len(pts),np.inf)
            for i in range(255):
                d=np.minimum(d,np.sum((pts-pts[ids[-1]])**2,axis=1))
                ids.append(int(np.argmax(d)))
            self.samples[oid]=pts[ids]
        return self.samples[oid]

    def view(self,oid,p,yaw=None):
        lo,hi,center=self.box(oid)
        eye=np.array(p,dtype=float);eye[1]+=self.camera[0]
        aim=center if yaw is None else eye+np.array([math.cos(yaw),0.,math.sin(yaw)])
        return EndpointMap.bim_score(self,eye,aim,self.surface_samples(oid),lo,hi,oid)

    def bim(self,oid,island,attempt):
        _,_,center=self.box(oid)
        if self.surface_samples(oid) is None:return None
        rng=np.random.default_rng(seed('/'.join(map(str,(self.scene,'bim',oid,island,attempt)))))
        angle=rng.uniform(0,2*np.pi,100);r=6*np.sqrt(rng.random(100))
        pos=np.stack([np.cos(angle)*r,np.sin(angle)*r],axis=1)
        vel=rng.uniform(-.5,.5,pos.shape);personal=pos.copy()
        val=np.zeros(100);best=0.; winner=None; tested=0; seen={}
        for gen in range(5):
            for j,x in enumerate(pos):
                for p in self.ground(center[[0,2]]+x,oid,island):
                    if np.linalg.norm(p[[0,2]]-center[[0,2]])>6.:continue
                    key=p.tobytes()
                    if key not in seen:seen[key]=self.view(oid,p)
                    q=seen[key];tested+=1
                    if q>val[j]:val[j]=q;personal[j]=x
                    if q>best:best=q;winner=p.copy()
            if gen<4:
                aim=winner[[0,2]]-center[[0,2]] if winner is not None else np.zeros(2)
                vel=.9*vel+.5*rng.random(pos.shape)*(personal-pos)+.3*rng.random(pos.shape)*(aim-pos)
                pos+=vel
                pos*=np.minimum(1.,6./np.maximum(1.e-8,np.linalg.norm(pos,axis=1)))[:,None]
        return None if winner is None else dict(points=[winner.tolist()],quality=best,tested=tested)

    def proposal(self,oid,island,attempt=0):
        key=(oid,island,attempt)
        if key not in self.proposals:
            file=ROOT/'candidates'/self.method/self.ds/self.scene/(f'{oid}_{island}_{attempt}.json')
            if file.exists(): val=json.loads(file.read_bytes())
            else:
                val=self.mapg(oid,island) if self.method=='mapg' else self.bim(oid,island,attempt)
                atomic(file,json.dumps(val,allow_nan=False).encode())
            self.proposals[key]=val
        return self.proposals[key]

    def hov(self,start,owners,island):
        offers=[[i,None,None] for i in owners]
        if island<0 or not self.tree:return None,offers
        ds,js=self.tree.query(start,k=min(24,len(self.nodes)))
        starts=[]
        for gap,j in zip(np.atleast_1d(ds),np.atleast_1d(js)):
            if gap>2.5:break
            q=route(self.pf,start,self.nodes[j])
            if q and q[0]<=2.5:starts.append((q[0],int(j)))
        if not starts:return None,offers
        # One shortest-path search per attachment; cost includes the approach edge.
        cost,pred=dijkstra(self.graph,indices=[j for _,j in starts],return_predecessors=True)
        cost+=np.array([v for v,_ in starts])[:,None]
        bestrow=cost.argmin(axis=0); pathcost=cost[bestrow,np.arange(len(self.nodes))]
        reached=np.flatnonzero(np.isfinite(pathcost))
        if not len(reached):return None,offers
        choices=[]
        for i,oid in enumerate(owners):
            if oid not in self.tris:continue
            center=self.box(oid)[2]
            # Attach object node to the nearest reachable Voronoi vertex in 3D.
            j=int(reached[np.argmin(np.linalg.norm(self.nodes[reached]-center,axis=1))])
            offers[i]=[oid,self.nodes[j].tolist(),float(pathcost[j])]
            choices.append((pathcost[j],oid,j))
        if not choices:return None,offers
        _,oid,j=min(choices);row=int(bestrow[j]);chain=[j]
        while pred[row,chain[-1]]>=0:chain.append(int(pred[row,chain[-1]]))
        chain.reverse()
        return dict(oid=oid,point=self.nodes[j].tolist(),center=self.box(oid)[2].tolist(),quality=None,
                    waypoints=self.nodes[chain].tolist(),graph_nodes=len(self.nodes)),offers

    def select(self,category,start):
        owners=sorted(self.categories.get(category,()))
        island=self.pf.get_island(start.astype('f4'))
        if self.method=='hovsg':return self.hov(start,owners,island)
        offers=[]; options=[]
        for oid in owners:
            prop=self.proposal(oid,island) if island>=0 and oid in self.tris else None
            if prop is None:
                offers.append([oid,None,None]);continue
            near=min(prop['points'],key=lambda p:np.linalg.norm(np.array(p)-start))
            offers.append([oid,near,None])
            options.append((np.linalg.norm(np.array(near)-start),oid,prop,len(offers)-1))
        if self.method=='bim':options=sorted(options,key=lambda z:(z[0],z[1]))[:3]
        choices=[]
        for _,oid,prop,index in options:
            query=hs.MultiGoalShortestPath()
            query.requested_start=start.astype('f4');query.requested_ends=np.array(prop['points'],'f4')
            if self.pf.find_path(query) and math.isfinite(query.geodesic_distance):
                p=prop['points'][query.closest_end_point_index];d=float(query.geodesic_distance)
                offers[index]=[oid,p,d]
                choices.append(((-prop['quality'] if self.method=='mapg' else 0.),d,oid,p,prop['quality']))
        if not choices:return None,offers
        _,_,oid,p,q=min(choices)
        return dict(oid=oid,center=self.box(oid)[2].tolist(),point=p,quality=q),offers
