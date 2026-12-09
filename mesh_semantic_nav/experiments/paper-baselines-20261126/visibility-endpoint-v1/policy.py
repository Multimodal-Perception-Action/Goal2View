"""Visibility-aware selection and STOP as independent switches around the frozen controller."""
import hashlib
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from dual_map.hssd_policy import DualMapPolicy, NEAR_METRES, wrap


def approaches(free,res,step,turn):
    # A legal last translation in one of the controller's discrete heading bins.
    # The unchanged controller additionally checks the continuous Habitat NavMesh before moving.
    pad=int(np.ceil(step/res))+2
    arr=np.pad(free,pad)
    result=np.zeros_like(free)
    for i in range(round(2*np.pi/turn)):
        yaw=i*turn
        ok=free.copy()
        for t in np.linspace(0,step,2*pad):
            dr,dc=np.rint(t/res*np.array([np.sin(yaw),np.cos(yaw)])).astype(int)
            ok &= arr[pad+dr:pad+dr+free.shape[0],pad+dc:pad+dc+free.shape[1]]
        result|=ok
    return result


class VisibilityPolicy(DualMapPolicy):
    def __init__(self,*args,rays,camera,features,select,stop,**kwargs):
        super().__init__(*args,**kwargs)
        self.rays=rays;self.camera=camera;self.features=features
        self.select_mode=select;self.stop_mode=stop
        self.veto=False;self.denied=0;self.alignment_turns=0;self.confirmations=0
        self.fallbacks=0
        self.category=args[2]

    def snapshot(self,pos):
        super().snapshot(pos)
        self.raw=self.target.copy()
        self.veto=False
        self.rejected=np.zeros_like(self.free)
        # 2.5 cm vertical quantization only for the precomputed view-quality field.
        h=round(float(pos[1])/.025)*.025
        key=(self.category,h,self.free.shape,hashlib.sha256(np.packbits(self.free)).digest())
        if key not in self.features:
            eye,hfov,vfov=self.camera
            legal=self.raw & approaches(self.free,self.res,self.step,self.turn)
            cells=np.argwhere(legal); coords=self.cells(cells)
            scores=np.full(self.free.shape,-1.,dtype=np.float32)
            owners=np.full(self.free.shape,-1,np.int32)
            headings=np.zeros(self.free.shape,np.float32)
            for item,mask in self.entities:
                if item["max_y"]<pos[1]-.3 or item["min_y"]>pos[1]+2.1:continue
                margin=int(math.ceil(NEAR_METRES/self.sem_res))+2
                dist=distance_transform_edt(~np.pad(mask,margin))*self.sem_res
                uv=np.rint(coords/self.sem_res-(np.array(item["origin_xz"])-margin)).astype(int)
                inside=np.flatnonzero((uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<dist.shape[1])&(uv[:,1]<dist.shape[0]))
                ds=dist[uv[inside,1],uv[inside,0]]
                indices=inside[(ds>0)&(ds<=NEAR_METRES)]
                if not len(indices):continue
                obj=int(item["node_id"]); seen=[]; heading=[]
                for chunk in np.array_split(indices,max(1,math.ceil(len(indices)/512))):
                    src=np.c_[coords[chunk,0],np.full(len(chunk),h+eye),coords[chunk,1]]
                    quality,theta=self.rays.measure(src,obj,hfov=hfov,vfov=vfov)
                    seen.extend(quality);heading.extend(theta)
                seen=np.array(seen); heading=np.array(heading)
                chosen=seen>=max(4/48, .65*seen.max())
                rc=cells[indices[chosen]]; q=seen[chosen];theta=heading[chosen]
                better=q>scores[rc[:,0],rc[:,1]]
                rr,cc=rc[better].T
                scores[rr,cc]=q[better];owners[rr,cc]=obj;headings[rr,cc]=theta[better]
            if len(self.features)>=48:self.features.pop(next(iter(self.features)))
            self.features[key]=(scores>=0,owners,headings)
        self.good,self.view_owner,self.heading=self.features[key]
        self.target=self.good if self.stop_mode else self.raw

    def plan(self,pos):
        saved=self.target
        try:
            strict=self.select_mode or self.veto
            self.target=(self.good & ~self.rejected) if strict else self.raw
            ok=super().plan(pos)
            if not ok and self.select_mode and not self.stop_mode:
                # Selection-only keeps the original STOP and uses the old region if no qualified plan exists.
                self.fallbacks+=1
                self.target=self.raw
                ok=super().plan(pos)
            return ok
        finally:self.target=saved

    def act(self):
        pos,yaw=self.pose()
        if self.height is None or abs(self.height-pos[1])>.35:
            self.snapshot(pos);self.route=None
        cell=self.rc(pos[[0,2]])
        if self.stop_mode and self.is_cell(cell) and self.raw[cell]:
            if self.good[cell] and not self.rejected[cell]:
                obj=int(self.view_owner[cell]);eye,hfov,vfov=self.camera
                sensor=pos.copy();sensor[1]+=eye
                score,desired=self.rays.measure(sensor,obj,yaw,hfov,vfov)
                if score[0]>=4/48:
                    self.confirmations+=1
                    return self.stop("confirmed_visible_region")
                delta=wrap(desired[0]-yaw)
                if abs(delta)>self.turn/2+1e-6:
                    self.alignment_turns+=1
                    return "TURN_RIGHT" if delta>0 else "TURN_LEFT"
                # Current continuous pose failed the visibility check even after facing the instance.
                row,col=cell
                self.rejected[max(0,row-1):row+2,max(0,col-1):col+2]=True
                self.route=None
            if not self.veto:
                self.veto=True;self.denied+=1;self.route=None
        # Only the explicit STOP branch above may accept a candidate when STOP validation is on.
        if self.stop_mode:
            if not hasattr(self,"empty") or self.empty.shape!=self.raw.shape:self.empty=np.zeros_like(self.raw)
            self.target=self.empty
        else:self.target=self.raw
        return super().act()
