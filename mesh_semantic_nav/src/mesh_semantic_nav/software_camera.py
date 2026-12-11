"""Pinhole RGB-D from the current simulated scene when RTX is unavailable."""
import numpy as np


def clip_near(points, near=.04):
    vertices=[]
    for a,b in zip(np.roll(points,1,axis=0),points):
        if (a[2]>=near)!=(b[2]>=near):
            vertices.append(a+(b-a)*((near-a[2])/(b[2]-a[2])))
        if b[2]>=near:
            vertices.append(b)
    return vertices


def render(triangles, colours, intrinsics, size):
    width,height=size
    rgb=np.full((height,width,3),130,np.uint8)
    depth=np.full((height,width),np.inf,np.float32)
    for points,colour in zip(triangles,colours):
        if np.max(points[:,2]) < .04:
            continue
        vertices=clip_near(points) if np.min(points[:,2]) < .04 else points
        for k in range(1,len(vertices)-1):
            tri=np.asarray([vertices[0],vertices[k],vertices[k+1]])
            z=tri[:,2]
            projected=(tri@intrinsics.T)[:,:2]/z[:,None]
            lower=np.maximum(0,np.floor(projected.min(axis=0))).astype(int)
            upper=np.minimum([width-1,height-1],np.ceil(projected.max(axis=0))).astype(int)
            if np.any(lower>upper): continue
            a,b=projected[1:]-projected[0]
            det=a[0]*b[1]-a[1]*b[0]
            if abs(det)<1e-9: continue
            x0,y0=lower; x1,y1=upper
            yy,xx=np.ogrid[y0:y1+1,x0:x1+1]
            x,y=xx-projected[0,0],yy-projected[0,1]
            u=(b[1]*x-b[0]*y)/det; v=(a[0]*y-a[1]*x)/det
            inside=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1.+1e-8)
            local_z=depth[y0:y1+1,x0:x1+1]
            with np.errstate(divide='ignore',invalid='ignore'):
                current=1./((1.-u-v)/z[0]+u/z[1]+v/z[2])
            visible=inside&(current<local_z)
            local_z[visible]=current[visible]
            rgb[y0:y1+1,x0:x1+1][visible]=colour
    return rgb,depth


class SoftwareSceneCamera:
    def __init__(self, simulator, offset, optical, size=(480,360)):
        self.sim=simulator
        self.offset,self.optical,self.size=offset,optical,size
        width,height=size
        self.intrinsics=np.array([[width*.72,0.,(width-1)/2],[0.,width*.72,(height-1)/2],[0.,0.,1.]])
        self.meshes=[]
        from pxr import Usd,UsdGeom
        for suffix in ('geometry','VerificationMarkers'):
            root=simulator.stage.GetPrimAtPath('/World/Scene/'+suffix)
            if not root:
                continue
            for prim in Usd.PrimRange(root):
                if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':
                    continue
                mesh=UsdGeom.Mesh(prim)
                arr=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
                faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                indices=[]; start=0
                for n in mesh.GetFaceVertexCountsAttr().Get():
                    polygon=faces[start:start+n]; start+=n
                    indices.extend((polygon[0],polygon[i],polygon[i+1]) for i in range(1,n-1))
                name=prim.GetName()
                colour=(0,0,0) if name=='black' else (255,255,255) if name=='white' else (170,170,170)
                dynamic=suffix=='VerificationMarkers' and bool(prim.GetParent().GetCustomDataByKey('verificationEntity'))
                self.meshes.append((prim,arr[np.asarray(indices)].reshape(-1,3,3),colour,dynamic))
        cache=UsdGeom.XformCache()
        self.static=[(self.world_points(prim,pts,cache),colour) for prim,pts,colour,moving in self.meshes if not moving]
        self.moving=[(prim,pts,colour) for prim,pts,colour,moving in self.meshes if moving]
        self.cube=np.array([[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5]],
                            [[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]]])
        a,b=self.cube
        squares=[a,b,*[np.array([a[i],a[(i+1)%4],b[(i+1)%4],b[i]]) for i in range(4)]]
        self.box_faces=np.asarray([q[idx] for q in squares for idx in ([0,1,2],[0,2,3])])

    @staticmethod
    def world_points(prim,triangles,cache):
        matrix=np.asarray(cache.GetLocalToWorldTransform(prim)).T
        return triangles@matrix[:3,:3].T+matrix[:3,3]

    def capture(self):
        from pxr import UsdGeom
        from .isaac_backend import quaternion_matrix
        cache=UsdGeom.XformCache()
        mesh=list(self.static)
        for prim,points,colour in self.moving:
            if UsdGeom.Imageable(prim).ComputeVisibility()!='invisible':
                mesh.append((self.world_points(prim,points,cache),colour))
        for schema,_ in self.sim.props.values():
            prim=schema.GetPrim()
            if prim.IsA(UsdGeom.Cube) and UsdGeom.Imageable(prim).ComputeVisibility()!='invisible':
                mesh.append((self.world_points(prim,self.box_faces,cache),(128,128,128)))
        base,q=self.sim.robot.get_world_pose()
        rotation=quaternion_matrix(q)
        origin=base+rotation@self.offset
        world_from_camera=rotation@self.optical
        triangles=np.concatenate([(tri-origin)@world_from_camera for tri,_ in mesh])
        colours=[colour for tri,colour in mesh for _ in tri]
        return render(triangles,colours,self.intrinsics,self.size)
