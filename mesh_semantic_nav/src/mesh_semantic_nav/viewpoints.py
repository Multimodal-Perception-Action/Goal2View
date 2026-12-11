"""Known mesh visibility for goals that explicitly require observing a target."""
import math
import numpy as np

from .localization import wrap


class MeshVisibility:
    def __init__(self, entity, camera_height=.24, yaw_error=.18):
        self.entity = entity
        self.camera_height = camera_height
        self.yaw_error = yaw_error
        self.geometry_version = None

    def prepare(self, bundle):
        version = (id(bundle), bundle.metadata.get('geometry_version',0))
        if self.geometry_version == version:
            return
        self.geometry_version = version
        target_id = bundle.entities.index(bundle.entity(self.entity))
        target = bundle.vertices[bundle.triangles[bundle.face_entities==target_id]]
        self.target_points = target.mean(axis=1)
        if len(self.target_points) > 12:
            self.target_points = self.target_points[np.linspace(0,len(target)-1,12,dtype=int)]
        triangles = bundle.vertices[bundle.triangles[bundle.face_entities!=target_id]]
        self.a = triangles[:,0]
        self.ab = triangles[:,1]-self.a
        self.ac = triangles[:,2]-self.a

    def bearing(self, xy, floor_z):
        origin = np.r_[xy, floor_z+self.camera_height]
        offset = origin-self.a
        for target in self.target_points:
            direction = target-origin
            product = np.cross(direction,self.ac)
            det = np.einsum('ij,ij->i',self.ab,product)
            with np.errstate(divide='ignore',invalid='ignore'):
                u = np.einsum('ij,ij->i',offset,product)/det
                edge = np.cross(offset,self.ab)
                v = (edge @ direction)/det
                t = np.einsum('ij,ij->i',self.ac,edge)/det
            if not ((abs(det)>1e-10)&(u>=0.)&(v>=0.)&(u+v<=1.)&(t>1e-5)&(t<.9999)).any():
                return math.atan2(direction[1],direction[0])
        return None

    def restrict(self, bundle, region, grid):
        self.prepare(bundle)
        region.view_yaws = np.full(grid.free.shape,np.nan)
        for row in np.argwhere(region.standable):
            cell = tuple(row)
            yaw = self.bearing(grid.xy(cell),grid.z)
            if yaw is None:
                region.standable[cell] = region.reachable[cell] = False
            else:
                region.view_yaws[cell] = yaw
        if not region.reachable.any():
            region.status = 'no_visible_reachable_stance'
        return region

    def at_pose(self, bundle, pose, floor_z):
        self.prepare(bundle)
        heading = self.bearing(pose[:2],floor_z)
        return heading, heading is not None and abs(wrap(heading-pose[2])) <= self.yaw_error
