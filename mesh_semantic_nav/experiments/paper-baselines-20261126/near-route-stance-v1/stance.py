"""Rank near-shortest candidates by locally executable, visible, near-object stopping poses."""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from dual_map.hssd_policy import NEAR_METRES
from replay_gate import distances, visibility


class Stance:
    def __init__(self,pf,rays,cam,maps,scene,step):
        import json
        self.pf,self.rays,self.cam,self.step=pf,rays,cam,float(step)
        meta=json.loads((maps/(scene+".json")).read_bytes())
        self.items={int(r["node_id"]):r for r in meta["entities"]}
        self.res=meta["resolution"]
        self.mask_file=maps/(scene+".npz")
        self.masks={}
        self.cache={}
        ang=np.arange(8)*math.pi/4
        self.offsets=.5*self.step*np.column_stack((np.cos(ang),np.zeros(8),np.sin(ang)))

    def lookup(self,oid):
        if oid not in self.masks:
            with np.load(self.mask_file) as z:
                foot=z[str(oid)]
            pad=math.ceil(NEAR_METRES/self.res)+2
            self.masks[oid]=((np.asarray(self.items[oid]["origin_xz"])-pad)*self.res,
                             distance_transform_edt(~np.pad(foot,pad))*self.res)
        return self.masks[oid]

    def stability(self,oid,xyz,cut):
        key=(oid,xyz.tobytes(),cut)
        if key in self.cache:return self.cache[key]
        origin,dist=self.lookup(oid)
        probes=[]
        for dx in self.offsets:
            intended=np.asarray(xyz+dx,"f4")
            actual=self.pf.try_step_no_sliding(xyz,intended)
            if not np.isfinite(actual).all() or np.linalg.norm((actual-intended)[[0,2]])>.025 or abs(actual[1]-xyz[1])>self.step:
                continue
            u,v=np.rint((actual[[0,2]]-origin)/self.res).astype(int)
            if 0<=u<dist.shape[1] and 0<=v<dist.shape[0] and 0<dist[v,u]<=NEAR_METRES:
                probes.append(actual)
        count=0
        if probes:
            vis=visibility(self.rays,self.cam,np.asarray(probes,"f4"),oid)
            count=int(np.count_nonzero(vis>=cut))
        self.cache[key]=count
        return count

    def choose(self,start,pts,oid,cut,allowed,original):
        if original is None:
            return None,dict(shortlisted=0,old_support=None,new_support=None,extra_m=None)
        ds=distances(self.pf,start,pts[allowed])
        by_id={int(i):float(d) for i,d in zip(allowed,ds)}
        old_d=by_id[original]
        assert math.isfinite(old_d)
        best_distance=min(by_id.values())
        # Native multi-goal search resolves exact ties; retain the old endpoint on equal support.
        nearby=[i for i,d in by_id.items() if d<=best_distance+self.step+1e-6]
        assert original in nearby, (old_d,best_distance)
        values={i:self.stability(oid,pts[i],cut) for i in nearby}
        high=max(values.values())
        chosen=original if values[original]==high else min((i for i in nearby if values[i]==high), key=lambda i:(by_id[i],i))
        return chosen,dict(shortlisted=len(nearby),old_support=values[original],new_support=values[chosen],
                           extra_m=by_id[chosen]-old_d,old_geodesic_m=old_d,new_geodesic_m=by_id[chosen])

