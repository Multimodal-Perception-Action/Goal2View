"""Full-precision known-map ObjectNav adapter. Never accepts an episode or evaluator."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

if __package__:
    from .upstream.planning import multi_source_goals
else:
    from upstream.planning import multi_source_goals

MAPS=Path(__file__).resolve().parent/"semantic_maps"
NEAR_METRES=0.75           # Existing project's "near" primitive.
METRES_PER_PIXEL=0.05      # Existing MP3D fine-grid configuration.


def wrap(x):
    return (x+math.pi)%(2*math.pi)-math.pi


class DualMapPolicy:
    def __init__(self, sim, scene_id, category, *, step_m,turn_deg, maps=MAPS):
        self.sim=sim;self.pf=sim.pathfinder
        if not self.pf.is_loaded:raise ValueError("No traversal mesh loaded")
        self.step=float(step_m);self.turn=math.radians(turn_deg)
        self.res=METRES_PER_PIXEL
        self.bounds=np.array(self.pf.get_bounds())
        self.origin=self.bounds[0,[0,2]]
        scene_id=Path(scene_id).name.split(".")[0]
        md=json.loads((Path(maps)/(scene_id+".json")).read_bytes())
        with np.load(str(Path(maps)/(scene_id+".npz")),allow_pickle=False) as arrays:
            self.entities=[(x,arrays[str(x["node_id"])]) for x in md["entities"] if x["category"]==category]
        self.sem_res=md["resolution"]
        self.stop_reason=None;self.plans=0;self.commands=0;self.stalls=0;self.trace=[]
        self.history={};self.last_forward=None;self.route=None
        self.height=None;self.last_snapshot=None

    def pose(self):
        s=self.sim.get_agent(0).get_state();q=s.rotation
        heading=Rotation.from_quat([q.x,q.y,q.z,q.w]).apply([0.,0.,-1.])
        return np.asarray(s.position,dtype=float),math.atan2(heading[2],heading[0])

    def rc(self,xz):
        return tuple(np.floor((xz-self.origin)/self.res).astype(int)[::-1])

    def cells(self, rows_cols):
        return self.origin+(np.asarray(rows_cols)[...,::-1]+0.5)*self.res

    def snapshot(self,pos):
        self.height=float(pos[1])
        self.free=np.asarray(self.pf.get_topdown_view(self.res,self.height),dtype=bool)
        self.target=np.zeros_like(self.free)
        self.banned=np.zeros_like(self.free)
        self.owner=np.full(self.free.shape,-1,dtype=np.int32)
        for item,mask in self.entities:
            # Floor association depends only on the current floor and object geometry.
            if item["max_y"]<self.height-.3 or item["min_y"]>self.height+2.1:
                continue
            margin=int(math.ceil(NEAR_METRES/self.sem_res))+2
            expanded=np.pad(mask,margin)
            d=distance_transform_edt(~expanded)*self.sem_res
            allowed=(d>0)&(d<=NEAR_METRES)
            xy0=(np.array(item["origin_xz"])-margin)*self.sem_res
            low=np.maximum(np.asarray(self.rc(xy0))-1,0)
            high=np.minimum(np.asarray(self.rc(xy0+np.array(allowed.shape[::-1])*self.sem_res))+2,self.free.shape)
            if np.any(high<=low): continue
            r,c=np.mgrid[low[0]:high[0],low[1]:high[1]]
            coords=self.cells(np.stack([r,c],axis=-1))
            uv=np.rint((coords-xy0)/self.sem_res).astype(int)
            u,v=uv[...,0],uv[...,1];ok=(u>=0)&(v>=0)&(u<allowed.shape[1])&(v<allowed.shape[0])
            keep=np.zeros_like(ok);keep[ok]=allowed[v[ok],u[ok]];keep &= self.free[r,c]
            self.target[r[keep],c[keep]]=True;self.owner[r[keep],c[keep]]=item["node_id"]
        self.last_snapshot=(self.height,int(self.free.sum()),int(self.target.sum()))

    def is_cell(self,rc):
        return 0<=rc[0]<self.free.shape[0] and 0<=rc[1]<self.free.shape[1]

    def stop(self,reason):
        self.stop_reason=reason
        return "STOP"

    def plan(self,p):
        start=self.rc(p[[0,2]])
        if not self.is_cell(start):return False
        grid=self.free&~self.banned
        if not grid[start]:
            # Rasterization at a boundary can exclude a navigable continuous start.
            # Bind only a local accessible cell after checking the actual connector.
            near=np.argwhere(grid[max(0,start[0]-2):start[0]+3,max(0,start[1]-2):start[1]+3])
            near+=np.maximum(np.array(start)-2,0)
            for rr in sorted(near,key=lambda q:np.linalg.norm(self.cells(q)-p[[0,2]])):
                xz=self.cells(rr);a=np.array([xz[0],p[1],xz[1]],np.float32)
                test=self.try_step(p,a)
                if np.linalg.norm(test[[0,2]]-xz)<.035:
                    start=tuple(rr);break
            else:return False
        goal,cells,_=multi_source_goals(grid,self.target,start)
        self.plans+=1
        if goal is None:return False
        self.route=self.cells(cells);self.route_i=0
        self.trace.append({"plan":self.plans,"endpoint_rc":list(map(int,goal)),
                           "instance_node":int(self.owner[goal]),"cells":len(cells)})
        return True

    def try_step(self,a,b):
        method=getattr(self.pf,"try_step_no_sliding",None)
        if method is None:method=self.pf.try_step
        return np.asarray(method(np.asarray(a,dtype=np.float32),np.asarray(b,dtype=np.float32)))

    def act(self):
        p,yaw=self.pose();xz=p[[0,2]]
        if self.height is None or abs(self.height-p[1])>.35:
            self.snapshot(p);self.route=None
        rc=self.rc(xz)
        if self.is_cell(rc) and self.target[rc]:
            return self.stop("at_standable_semantic_region")
        if self.last_forward is not None and np.linalg.norm(self.last_forward-xz)<self.step*.25:
            self.route=None;self.stalls+=1
        self.last_forward=None
        if self.route is None and not self.plan(p):
            return self.stop("no_same_floor_plan")
        dist=np.linalg.norm(self.route[self.route_i:]-xz,axis=1)
        self.route_i+=int(np.argmin(dist))
        if np.linalg.norm(self.route[self.route_i]-xz)>self.step and not self.plan(p):
            return self.stop("off_route")
        i=self.route_i
        while i+1<len(self.route) and np.linalg.norm(self.route[i]-xz)<1.55*self.step: i+=1
        delta=self.route[i]-xz
        angle=math.atan2(delta[1],delta[0]);key=(rc,round(yaw/self.turn))
        self.history[key]=self.history.get(key,0)+1
        # Choose among reachable one-step poses on this scene's known traversal surface.
        options=[]
        turns=round(2*math.pi/self.turn)
        for k in range(-(turns//2),turns-turns//2):
            th=yaw+k*self.turn
            nxt=p.copy();nxt[[0,2]]+=self.step*np.array([math.cos(th),math.sin(th)])
            actual=self.try_step(p,nxt)
            if not np.isfinite(actual).all() or np.linalg.norm(actual[[0,2]]-nxt[[0,2]])>.04:continue
            cell=self.rc(actual[[0,2]])
            if not self.is_cell(cell) or not self.free[cell] or self.banned[cell]:continue
            penalty=.045*max(0,self.history.get((cell,round(wrap(th)/self.turn)),0)-1)
            cost=np.linalg.norm(self.route[i]-actual[[0,2]])+.012*abs(k)+penalty
            options.append((cost,abs(wrap(th-angle)),k))
        if not options:return self.stop("no_valid_forward_motion")
        k=min(options)[2]
        if self.history[key]>5:
            # An undriveable waypoint can recur at coarse action angles.
            block=self.rc(self.route[i])
            if self.is_cell(block) and block!=rc:self.banned[block]=True
            self.route=None
            if self.history[key]>12:return self.stop("no_progress")
        self.commands+=1
        if k<0:return "TURN_LEFT"
        if k>0:return "TURN_RIGHT"
        self.last_forward=xz.copy()
        return "MOVE_FORWARD"
