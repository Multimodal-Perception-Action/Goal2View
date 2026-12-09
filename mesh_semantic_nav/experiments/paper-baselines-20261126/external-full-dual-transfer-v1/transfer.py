"""Plug a score or a graph into the unchanged SupportedNavigator via cooperative plan()."""
import io
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
sys.path.insert(0,str(E/'category-all-standpoints-v1'))
from episode import Scorer, RankedNavigator, Navigator, atomic, sha, Surface, inputs, habitat, finite, seed, validate_run, perform
from route_run import HovNavigator, LayeredSkeleton
sys.path.insert(0,str(E/'instance-observability-v1'))
from station_policy import SupportedNavigator

class ReadOnlyScores(Scorer):
    """Preserve legacy caches. Cache keys include the original ordered point coordinates."""
    def vector(self,method,category,pts,owners):
        key=method,category
        if key not in self.table:
            scores=np.empty(len(pts),float)
            for oid in np.unique(owners):
                ids=np.flatnonzero(owners==oid);cloud=np.ascontiguousarray(pts[ids])
                name=str(oid)+'-'+sha(cloud.tobytes())+'.npy'
                previous=self.root/method/name
                new=ROOT/'geometry-cache'/self.root.parent.name/self.root.name/method/name
                path=previous if previous.is_file() else new
                if path.exists():v=np.load(path,allow_pickle=False)
                else:
                    v=np.asarray(self.compute(method,int(oid),cloud),float)
                    stream=io.BytesIO();np.save(stream,v,allow_pickle=False);atomic(new,stream.getvalue())
                assert v.shape==(len(ids),) and np.isfinite(v).all()
                scores[ids]=v
            self.table[key]=scores
        return self.table[key]

class ScoringBackend(RankedNavigator):
    def __init__(self,sim,surf,cat):
        RankedNavigator.__init__(self,sim,surf,cat,self.ext_method,self.ext_scorer,self.ext_key)

    def plan(self,pos):
        self.backend_calls+=1
        if self.method!='habitat_snap':return super().plan(pos)
        # Transfer Snap's instance-centre projection onto the shared support.
        island=self.pf.get_island(pos.astype('f4'));eligible=np.flatnonzero(self.islands==island)
        if self.rejected:eligible=eligible[~np.isin(eligible,list(self.rejected))]
        shortlist=[]
        for oid in np.unique(self.owners[eligible]):
            ids=eligible[self.owners[eligible]==oid]
            center=self.scorer.geometry(oid)[2]
            snap=self.pf.snap_point(center.astype('f4'))
            if np.isfinite(snap).all() and self.pf.get_island(snap)==island:
                d=np.linalg.norm(self.pts[ids]-snap,axis=1)
                shortlist.extend(ids[d<=d.min()+1e-7])
        if not shortlist:
            self.stop_reason='no_eligible_snap';return False
        previous=self.islands
        try:
            self.islands=np.full_like(previous,-2147483648);self.islands[shortlist]=island
            ok=Navigator.plan(self,pos)
        finally:self.islands=previous
        if ok:self.trace[-1].update(shortlisted=len(shortlist),index=int(self.goal))
        return ok

class TransferScorer(SupportedNavigator, ScoringBackend):
    def __init__(self,sim,surf,category,method,scorer,key):
        self.ext_method,self.ext_scorer,self.ext_key=method,scorer,key
        self.backend_calls=0
        super().__init__(sim,surf,category,use_views=True)

class GraphBackend(HovNavigator):
    def __init__(self,sim,surf,category):
        super().__init__(sim,surf,category,self.ext_graph)
    def plan(self,pos):
        self.backend_calls+=1
        found=super().plan(pos)
        if found:
            # Apply the SAME detour cap to all methods, using the length of the proposed route.
            self.trace[-1]['geodesic_m']=self.trace[-1]['graph_cost_m']
        return found

class TransferGraph(SupportedNavigator,GraphBackend):
    def __init__(self,sim,surf,category,graph):
        self.ext_graph=graph;self.backend_calls=0
        super().__init__(sim,surf,category,use_views=True)
