"""Category-wide endpoint scores over the intact highest-system support surface."""
import io
import math
from pathlib import Path
import numpy as np
from common import atomic, seed, sha
from endpoints import EndpointMap
from native_view import NativeViewExpert
from restricted_partnr import choose as nominate
from score import engine
from nav3d import Navigator

HERE=Path(__file__).resolve().parent


class Scorer:
    def __init__(self,surface,vertices,faces,ds):
        self.surface=surface
        self.pool=EndpointMap(surface,vertices,faces,int(sha(surface.scene.encode())[:8],16))
        self.expert=NativeViewExpert(surface.rays,224)
        self.root=HERE/'scores'/ds/surface.scene
        self.table={}
        self.bounds_cache={}
        self.nominees={}
        self.bounded={}

    def view_winners(self,category,pts,owners,ids):
        from bounded_view import MTMaximum
        if category not in self.bounded:
            self.bounded[category]=MTMaximum(self,pts,owners,reuse=True)
        return self.bounded[category].selectable(ids)

    def geometry(self,oid):
        if oid not in self.bounds_cache:
            tri=self.pool.v[self.pool.f[self.pool.faces[oid]]]
            lo,hi=tri.min((0,1)),tri.max((0,1))
            area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
            rng=np.random.default_rng((self.pool.seed+int(oid))%2**32)
            subset=tri[rng.choice(len(tri),256,p=area.astype(float)/area.sum(dtype=float))]
            u,v=np.sqrt(rng.random(256)),rng.random(256)
            samples=subset[:,0]*(1-u[:,None])+subset[:,1]*(u*(1-v))[:,None]+subset[:,2]*(u*v)[:,None]
            self.bounds_cache[oid]=(lo,hi,(lo+hi)/2,np.ptp(tri.reshape(-1,3),axis=0).tolist(),samples)
        return self.bounds_cache[oid]

    def compute(self,method,oid,pts):
        pool=self.pool
        lo,hi,center,size,samples=self.geometry(oid)
        if method=='mapg':
            return [engine.score_point(p,center,dict(theta=0.,phi=0.,kappa=0.),1.,size) for p in pts]
        if method=='ok_robot':
            end=pool.grid_xy(center[[0,2]])
            scores=[]
            for p in pts:
                pool.ok.is_occ=pool.grid(p[1])
                cell=pool.grid_xy(p[[0,2]])
                scores.append(-(pool.ok.compute_s1(end,cell)+pool.ok.compute_s2(end,cell,8,4)+pool.ok.compute_s3(cell,8,1)))
            return scores
        if method=='bim':
            eyes=pts.copy()
            eyes[:,1]+=self.surface.camera[0]
            return [pool.bim_score(eye,center,samples,lo,hi,oid) for eye in eyes]
        if method=='mt_eqa_224':
            hf,vf=self.surface.camera[1:]
            return [self.expert.score(p,oid,lo,hi,hf,vf)[0] for p in pts]
        raise KeyError(method)

    def vector(self,method,category,pts,owners):
        key=(method,category)
        if key in self.table:
            return self.table[key]
        values=np.empty(len(pts),float)
        for oid in np.unique(owners):
            ids=np.flatnonzero(owners==oid)
            cloud=np.ascontiguousarray(pts[ids])
            digest=sha(cloud.tobytes())
            path=self.root/method/(str(oid)+'-'+digest+'.npy')
            if path.exists():
                v=np.load(path,allow_pickle=False)
            else:
                v=np.asarray(self.compute(method,int(oid),cloud),float)
                assert v.shape==(len(cloud),) and np.isfinite(v).all()
                stream=io.BytesIO()
                np.save(stream,v,allow_pickle=False)
                atomic(path,stream.getvalue())
            assert v.shape==(len(ids),) and np.isfinite(v).all()
            values[ids]=v
        self.table[key]=values
        return values

    def nominated_points(self,key,pos,pts,owners,available):
        selected=[]
        for oid in np.unique(owners[available]):
            ids=available[owners[available]==oid]
            # The frozen Furniture policy uses the start only to construct the static
            # world; its finite-pool ray test depends only on these points and seed.
            token=(key,int(oid),sha(ids.tobytes()))
            if token not in self.nominees:
                lo,hi,*_=self.geometry(oid)
                j,_=nominate(self.surface.pf,pos,self.surface.rays,pts[ids],int(oid),lo,hi,
                             seed(key+'/'+str(oid)))
                self.nominees[token]=None if j is None else int(ids[j])
            if self.nominees[token] is not None:
                selected.append(self.nominees[token])
        return np.array(selected,dtype=int)


class RankedNavigator(Navigator):
    def __init__(self,sim,surface,category,method,scorer,key):
        super().__init__(sim,surface,category)
        self.category,self.method,self.scorer,self.key=category,method,scorer,key

    def plan(self,pos):
        island=self.pf.get_island(pos.astype('f4'))
        ids=np.flatnonzero(self.islands==island)
        if self.rejected:
            ids=ids[~np.isin(ids,list(self.rejected))]
        if not len(ids):
            return super().plan(pos)
        if self.method=='partnr_shared':
            shortlist=self.scorer.nominated_points(self.key,pos,self.pts,self.owners,ids)
        elif self.method=='mt_eqa_224' and getattr(self.scorer,'validated_view_search',False):
            shortlist=self.scorer.view_winners(self.category,self.pts,self.owners,ids)
        else:
            scores=self.scorer.vector(self.method,self.category,self.pts,self.owners)[ids]
            atol=1e-8 if self.method=='ok_robot' else 0.
            shortlist=ids[scores>=scores.max()-atol]
        if not len(shortlist):
            self.stop_reason='no_eligible_stance'
            return False
        # Delegate route construction, geodesic tie breaking and route tracing to
        # the exact published local configuration, then restore the global STOP map.
        all_islands=self.islands
        try:
            self.islands=np.full_like(all_islands,-2147483648)
            self.islands[shortlist]=island
            ok=super().plan(pos)
        finally:
            self.islands=all_islands
        if ok:
            assert self.goal in shortlist
            self.trace[-1].update(index=int(self.goal),eligible_count=len(ids),
                                  instance_count=len(np.unique(self.owners[ids])),shortlisted=len(shortlist))
        return ok
