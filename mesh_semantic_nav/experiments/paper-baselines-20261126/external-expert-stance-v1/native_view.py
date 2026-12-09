"""Native 224x224 expert rendering, with a conservative camera-space AABB crop."""
import itertools
import math
import numpy as np
from authors import ViewExpert,first_hit

class NativeViewExpert(ViewExpert):
    def __init__(self,rays,size=224):
        super().__init__(rays)
        self.size=size
        self.camera={}
        self.signs=np.asarray(list(itertools.product((0,1),repeat=3)),dtype=float)

    def grids(self,hfov,vfov):
        key=(float(hfov),float(vfov))
        if key in self.camera:return self.camera[key]
        u=(2*(np.arange(self.size)+.5)/self.size-1)*math.tan(hfov/2)
        v=(1-2*(np.arange(self.size)+.5)/self.size)*math.tan(vfov/2)
        out=[]
        for yaw in self.angles:
            a=math.radians(yaw)
            forward=np.array([math.cos(a),0,math.sin(a)])
            right=np.array([-math.sin(a),0,math.cos(a)])
            dirs=forward+u.reshape(1,-1,1)*right+v.reshape(-1,1,1)*np.array([0,1,0])
            out.append((yaw,forward,right,dirs.astype('f4')))
        self.camera[key]=(u,v,out)
        return self.camera[key]

    def score(self,p,oid,lo,hi,hfov,vfov):
        s=self.size
        origin=p.astype('f4').copy();origin[1]+=1.
        corners=lo+self.signs*(hi-lo)-origin
        u,v,views=self.grids(hfov,vfov)
        best=-1.;angle=None
        for yaw,forward,right,dirs in views:
            z=corners@forward
            val=0.
            if z.max()>0.:
                if z.min()>1e-5:
                    # Any visible point of a positive-depth convex box projects
                    # within the 2-D bounds of its projected vertices.
                    us=(corners@right)/z; vs=corners[:,1]/z
                    x0=max(0,int(np.searchsorted(u,us.min()))-1)
                    x1=min(s,int(np.searchsorted(u,us.max(),side='right'))+1)
                    y0=max(0,int(np.searchsorted(-v,-vs.max()))-1)
                    y1=min(s,int(np.searchsorted(-v,-vs.min(),side='right'))+1)
                else:x0,x1,y0,y1=0,s,0,s
                if x1>x0 and y1>y0:
                    rays=dirs[y0:y1,x0:x1].reshape(-1,3)
                    hit=first_hit(self.rays,np.broadcast_to(origin,rays.shape),rays)
                    idx=hit['primID']; ok=idx>=0
                    pix=np.zeros(len(idx),bool)
                    pix[ok]=self.rays.owners[idx[ok]]==oid
                    mask=np.zeros((s,s),bool);mask[y0:y1,x0:x1]=pix.reshape(y1-y0,x1-x0)
                    val=float(self.iou(self,mask))
            if val>best:best,angle=val,yaw
        return best,angle

