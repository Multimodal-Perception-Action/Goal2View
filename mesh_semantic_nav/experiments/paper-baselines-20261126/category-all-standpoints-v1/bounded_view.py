"""Exact MT-EQA maximum on a finite candidate set. Bounds retain all possible ties."""
import numpy as np
from authors import first_hit
from common import sha


class MTMaximum:
    def __init__(self,scorer,pts,owners,reuse=False):
        self.expert=scorer.expert
        self.pts,self.owners=pts,owners
        self.size=s=self.expert.size
        self.ref=(int(.25*s),int(.75*s),int(.25*s),int(.85*s))
        self.area=(self.ref[1]-self.ref[0])*(self.ref[3]-self.ref[2])
        self.gu,self.gv,self.angles=self.expert.grids(*scorer.surface.camera[1:])
        self.origin=pts.copy()
        self.origin[:,1]+=1.
        self.rect=np.zeros((len(pts),len(self.angles),4),np.int16)
        self.box={}
        for oid in np.unique(owners):
            allids=np.flatnonzero(owners==oid)
            lo,hi,*_=scorer.geometry(oid)
            vertices=lo+self.expert.signs*(hi-lo)
            self.box[oid]=vertices
            for k in range(0,len(allids),512):
                ids=allids[k:k+512]
                corners=vertices[None,:,:]-self.origin[ids,None,:]
                for j,(_,forward,right,_) in enumerate(self.angles):
                    z=corners@forward
                    front=z.min(axis=1)>1e-5
                    around=~front & (z.max(axis=1)>0.)
                    self.rect[ids[around],j]=(0,s,0,s)
                    if not np.any(front):continue
                    u=(corners[front]@right)/z[front]
                    v=corners[front,:,1]/z[front]
                    # Extra pixel on each side makes the box conservative even for
                    # floating-point edge ties in the author's camera-space crop.
                    x0=np.clip(np.searchsorted(self.gu,u.min(1))-2,0,s)
                    x1=np.clip(np.searchsorted(self.gu,u.max(1),side='right')+2,0,s)
                    y0=np.clip(np.searchsorted(-self.gv,-v.max(1))-2,0,s)
                    y1=np.clip(np.searchsorted(-self.gv,-v.min(1),side='right')+2,0,s)
                    self.rect[ids[front],j]=np.column_stack([x0,x1,y0,y1])
        x0,x1,y0,y1=self.rect.astype(int).transpose(2,0,1)
        l,r,t,b=self.ref
        overlap=np.maximum(0,np.minimum(x1,r)-np.maximum(x0,l))*np.maximum(0,np.minimum(y1,b)-np.maximum(y0,t))
        self.angle_upper=overlap/(self.area+1e-5)
        self.upper=self.angle_upper.max(1)
        self.exact=np.full(len(pts),np.nan)
        self.exact[self.upper==0]=0.
        if reuse:
            for oid in np.unique(owners):
                ids=np.flatnonzero(owners==oid)
                digest=sha(np.ascontiguousarray(pts[ids]).tobytes())
                path=scorer.root/'mt_eqa_224'/(str(oid)+'-'+digest+'.npy')
                if path.exists():
                    raw=np.load(path,allow_pickle=False)
                    assert raw.shape==(len(ids),) and (raw<=self.upper[ids]).all()
                    self.upper[ids]=self.exact[ids]=raw

    def hits(self,origin,dirs,oid):
        D=np.ascontiguousarray(dirs.reshape(-1,3),'f4')
        if not len(D):return 0
        ids=first_hit(self.expert.rays,np.broadcast_to(origin,D.shape),D)['primID']
        return np.count_nonzero((ids>=0)&(self.expert.rays.owners[np.maximum(ids,0)]==oid))

    def evaluate(self,i,threshold):
        origin,oid=self.origin[i],self.owners[i]
        best,remaining=0.,0.
        corners=self.box[oid]-origin
        l,r,t,b=self.ref
        bounds=self.angle_upper[i]
        for j in np.argsort(-bounds,kind='stable'):
            u=bounds[j]
            if u<=best:break
            if u<threshold:
                remaining=max(remaining,u)
                break
            _,forward,axis,dirs=self.angles[j]
            z=corners@forward
            x0,x1,y0,y1=0,self.size,0,self.size
            if z.max()<=0:
                bounds[j]=0.
                continue
            if z.min()>1e-5:
                proj_x=(corners@axis)/z
                proj_y=corners[:,1]/z
                x0=max(0,int(np.searchsorted(self.gu,proj_x.min()))-1)
                x1=min(self.size,int(np.searchsorted(self.gu,proj_x.max(),side='right'))+1)
                y0=max(0,int(np.searchsorted(-self.gv,-proj_y.max()))-1)
                y1=min(self.size,int(np.searchsorted(-self.gv,-proj_y.min(),side='right'))+1)
            left,right=max(l,x0),min(r,x1)
            top,bottom=max(t,y0),min(b,y1)
            if left>=right or top>=bottom:
                bounds[j]=0.
                continue
            inside=self.hits(origin,dirs[top:bottom,left:right],oid)
            u=inside/(self.area+1e-5)
            bounds[j]=u
            if u<=best:continue
            if u<threshold:
                remaining=max(remaining,u)
                continue
            slab=dirs[y0:y1,x0:x1]
            outside=np.ones(slab.shape[:2],bool)
            outside[top-y0:bottom-y0,left-x0:right-x0]=False
            others=self.hits(origin,slab[outside],oid)
            score=inside/(self.area+others+1e-5)
            bounds[j]=score
            best=max(best,score)
        self.upper[i]=max(best,remaining)
        if remaining<=best:self.exact[i]=best

    def selectable(self,ids):
        known=ids[np.isfinite(self.exact[ids])]
        threshold=float(self.exact[known].max()) if len(known) else 0.
        possible=ids[np.isnan(self.exact[ids]) & (self.upper[ids]>=threshold)]
        for i in possible[np.argsort(-self.upper[possible],kind='stable')]:
            if self.upper[i]<threshold:break
            self.evaluate(i,threshold)
            if np.isfinite(self.exact[i]):threshold=max(threshold,self.exact[i])
        winners=ids[self.exact[ids]==threshold]
        assert len(winners) and not np.any(np.isnan(self.exact[ids]) & (self.upper[ids]>=threshold))
        return winners
