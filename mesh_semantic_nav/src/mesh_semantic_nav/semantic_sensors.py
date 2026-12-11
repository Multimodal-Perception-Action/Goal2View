"""Semantic evidence derived from camera pixels, depth and fixed-map markers."""
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np

from .localization import Localization, wrap
from .revalidation import Finding, Revalidation


@dataclass
class RGBDFrame:
    id: str
    time: float
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    base_from_camera: np.ndarray


@dataclass(frozen=True)
class Landmark:
    id: int
    size: float
    floor: str
    world_from_marker: np.ndarray
    entity: str | None = None


@dataclass(frozen=True)
class PoseEstimate:
    xy_yaw: np.ndarray
    floor: str | None
    timestamp: float
    status: str


def transform(x, y, z, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c,-s,0.,x],[s,c,0.,y],[0.,0.,1.,z],[0.,0.,0.,1.]])


class MarkerObserver:
    def __init__(self, landmarks):
        import cv2
        self.cv = cv2
        self.landmarks = {item.id: item for item in landmarks}
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        self.frame = None
        self.markers = {}
        self.estimator = None

    def detect(self, frame):
        if frame is None:
            return {}
        if frame is self.frame:
            return self.markers
        self.frame, self.markers = frame, {}
        grey = self.cv.cvtColor(frame.rgb, self.cv.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(grey)
        if ids is None:
            return self.markers
        for id, pixels in zip(ids.ravel(), corners):
            item = self.landmarks.get(int(id))
            if item is None:
                continue
            u, v = pixels[0].mean(axis=0).round().astype(int)
            if not (0 <= v < frame.depth.shape[0] and 0 <= u < frame.depth.shape[1]):
                continue
            z = float(frame.depth[v,u])
            if not .08 < z < 6.:
                continue
            sides = np.linalg.norm(pixels[0] - np.roll(pixels[0],1,axis=0),axis=1)
            apparent_size = z * float(sides.max()) / max(frame.intrinsics[0,0],frame.intrinsics[1,1])
            if not .50 * item.size <= apparent_size <= 1.45 * item.size:
                continue
            matrix = np.eye(4)
            # Metric depth at the detected centre is less sensitive to a
            # planar PnP orientation flip than the square's pose estimate.
            pixel = np.r_[pixels[0].mean(axis=0),1.]
            matrix[:3,3] = z * np.linalg.solve(frame.intrinsics,pixel)
            self.markers[item.id] = frame.base_from_camera @ matrix
        return self.markers

    def __call__(self, check, observation, xy_yaw, bundle):
        frame = observation.rgbd
        pose = self.estimator.current if self.estimator is not None else None
        if (frame is None or pose is None or pose.status != 'verified' or pose.floor != check.floor
                or abs(pose.timestamp-frame.time) > .35):
            return None
        floor_z = next(f.z for f in bundle.floors if f.id == check.floor)
        world_from_base = transform(*xy_yaw[:2], floor_z, xy_yaw[2])
        if check.entity:
            matches = self.detect(frame)
            entity = bundle.entity(check.entity)
            item = next((e for e in self.landmarks.values() if e.entity == check.entity), None)
            if item is None:
                return None
            base_from_marker = matches.get(item.id)
            center = np.asarray(Revalidation.center(bundle, check.entity))
            if base_from_marker is not None:
                world_from_marker = world_from_base @ base_from_marker
                offset = np.asarray(entity.properties.get('marker_to_center', (0.,0.,0.)))
                # These fixtures track planar translations of registered objects.
                # The marker's catalog rotation specifies its mounting offset.
                new = world_from_marker[:2,3] + (item.world_from_marker[:3,:3] @ offset)[:2]
                state = 'moved' if np.linalg.norm(new-center) >= .10 else 'present'
                return Finding(check.id, frame.id, frame.time, tuple(xy_yaw), state, xy=tuple(new),
                               floor=check.floor, pose_verified=True)
            # Project the original marker patch. A nearer measured surface is
            # an occluder, and missing depth cannot establish absence.
            world_from_marker = item.world_from_marker.copy()
            world_from_marker[:2,3] += center - np.asarray(entity.properties['initial_center'])
            camera_from_marker = np.linalg.inv(world_from_base @ frame.base_from_camera) @ world_from_marker
            coverage = self.clear_coverage(frame, camera_from_marker, item.size)
            return Finding(check.id, frame.id, frame.time, tuple(xy_yaw), 'absent', coverage,
                           floor=check.floor, pose_verified=True)
        return None  # The same scan-derived feedback is supplied by Navigator.

    @staticmethod
    def clear_coverage(frame, camera_from_marker, size):
        sample = np.linspace(-.5, .5, 5) * size
        points = np.array([[x,y,0.,1.] for y in sample for x in sample]) @ camera_from_marker.T
        valid = points[:,2] > .08
        uv = points[valid,:3] @ frame.intrinsics.T
        pixels = np.rint(uv[:,:2] / uv[:,2:3]).astype(int)
        x,y = pixels.T
        in_frame = (x>=0)&(x<frame.depth.shape[1])&(y>=0)&(y<frame.depth.shape[0])
        measured = frame.depth[y[in_frame],x[in_frame]]
        clear = np.isfinite(measured)&(measured<6.)&(measured>uv[in_frame,2]+.06)
        return float(clear.sum()) / len(points)


class SemanticPoseProvider:
    def __init__(self, grids, initial, floor, observer, wheel_radius=.03, wheel_base=.1125):
        self.grids, self.observer = grids, observer
        observer.estimator = self
        self.current = PoseEstimate(np.asarray(initial[:3]),floor,0.,'prior')
        self.floor = floor
        self.last_frame = None
        self.last_verified = -np.inf
        self.odom = self.localizer(floor, initial[:3])
        self.odom.wheel_radius, self.odom.wheel_base = wheel_radius, wheel_base

    def localizer(self, floor, xy_yaw):
        drive = ({'wheel_radius':self.odom.wheel_radius, 'wheel_base':self.odom.wheel_base}
                 if hasattr(self,'odom') else {})
        return Localization(self.grids[floor], xy_yaw, **drive)

    @staticmethod
    def sees_floor(frame,grid,xy_yaw):
        rows,cols=frame.depth.shape
        y,x=np.mgrid[int(rows*.58):rows:5,0:cols:5]
        depths=frame.depth[y,x]
        valid=np.isfinite(depths)&(depths>.12)&(depths<3.)
        rays=np.stack((x[valid],y[valid],np.ones(valid.sum())),axis=0)
        points=(np.linalg.solve(frame.intrinsics,rays)*depths[valid]).T
        base=points@frame.base_from_camera[:3,:3].T+frame.base_from_camera[:3,3]
        ground=base[abs(base[:,2])<.045,:2]
        if len(ground)<20:
            return False
        rot=transform(0.,0.,0.,xy_yaw[2])[:2,:2]
        xy=ground@rot.T+xy_yaw[:2]
        cols,rows=np.floor((xy-np.asarray(grid.origin))/grid.resolution).astype(int).T
        within=(rows>=0)&(cols>=0)&(rows<grid.supported.shape[0])&(cols<grid.supported.shape[1])
        return int(grid.supported[rows[within],cols[within]].sum())>=20

    def update(self, observation, expected_floor=None, in_transit=False):
        if observation.timestamp == self.current.timestamp and self.current.status != 'prior' and not in_transit:
            if expected_floor is None or self.current.floor == expected_floor:
                return self.current
        frame = observation.rgbd
        candidates = {}
        if frame is not None and frame.id != self.last_frame and 0. <= observation.timestamp-frame.time <= .35:
            self.last_frame = frame.id
            for id, observed in self.observer.detect(frame).items():
                marker = self.observer.landmarks[id]
                if marker.entity is not None or marker.floor not in self.grids:
                    continue
                location=marker.world_from_marker[:3,3]
                if abs(location[2]-self.grids[marker.floor].z-observed[2,3]) <= .08:
                    candidates.setdefault(marker.floor, []).append((location[:2],observed[:2,3]))
        verified = []
        for floor, points in candidates.items():
            for (wa,ba),(wb,bb) in combinations(points,2):
                a,b=wb-wa,bb-ba
                if min(np.linalg.norm(a),np.linalg.norm(b))<.12 or abs(np.linalg.norm(a)-np.linalg.norm(b))>.05:
                    continue
                yaw=wrap(math.atan2(a[1],a[0])-math.atan2(b[1],b[0]))
                rotation=transform(0.,0.,0.,yaw)[:2,:2]
                origin=(wa+wb-rotation@(ba+bb))/2
                if sum(np.linalg.norm(w-origin-rotation@p)<=.08 for w,p in points)<2:
                    continue
                seed=np.r_[origin,yaw]
                estimator = self.localizer(floor,seed)
                estimator.scan_match(observation)
                if estimator.status == 'matched':
                    verified.append((estimator.residual,floor,estimator))
                elif frame is not None and self.sees_floor(frame,self.grids[floor],seed):
                    verified.append((.15,floor,self.localizer(floor,seed)))
        if not in_transit and verified:
            verified.sort(key=lambda row:(row[0],row[1]))
            best, floor, estimator = verified[0]
            ambiguous = any(other != floor and value <= best+.02 for value,other,_ in verified)
            if not ambiguous and (expected_floor is None or floor==expected_floor):
                self.floor,self.odom = floor,estimator
                self.odom.last_time = observation.timestamp
                self.last_verified = observation.timestamp
                self.current = PoseEstimate(estimator.pose.copy(),floor,observation.timestamp,'verified')
                return self.current
        xy_yaw = self.odom.pose.copy() if observation.timestamp==self.odom.last_time else self.odom.update(observation)
        status = 'transit' if in_transit else 'lost' if self.odom.status=='lost' else 'tracking'
        if not in_transit and (len(candidates)>1 or any(floor!=expected_floor for _,floor,_ in verified)
                               and expected_floor is not None):
            status = 'ambiguous'
        if status == 'tracking' and observation.timestamp-self.last_verified <= .6 and self.odom.status=='matched':
            status = 'verified'
        self.current = PoseEstimate(xy_yaw.copy(),None if in_transit else self.floor,observation.timestamp,status)
        return self.current
