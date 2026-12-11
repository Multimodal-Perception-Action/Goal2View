"""Sensor evidence overlays. Immutable source occupancy cannot be erased."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import binary_dilation
from .types import MapDelta
from .geometry import segment_free


def line_cells(a, b):
    count = max(abs(a[0]-b[0]), abs(a[1]-b[1])) + 1
    return np.rint(np.linspace(a, b, count)).astype(int)


class EvidenceMap:
    def __init__(self, grid, robot, confirmations=2, ttl=3.):
        self.grid = grid; self.robot = robot; self.confirmations = confirmations; self.ttl = ttl
        self.hits = np.zeros(grid.supported.shape, np.int16)
        self.clears = np.zeros_like(self.hits)
        self.last = np.full(grid.supported.shape, -np.inf)
        self.occupied = np.zeros(grid.supported.shape, bool)
        self.last_observation_time=-np.inf
        radius = math.ceil((robot.radius + robot.margin) / grid.resolution)
        yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
        self.structure = xx*xx+yy*yy <= radius*radius

    def observe(self, observation, pose):
        grid = self.grid; before = grid.dynamic_blocked.copy()
        if observation.timestamp<self.last_observation_time: raise ValueError('Out-of-order observation')
        if observation.timestamp==self.last_observation_time:
            return MapDelta(f'scan_{observation.timestamp:.6f}',observation.timestamp,grid.floor,[],[])
        self.last_observation_time=observation.timestamp
        start = grid.cell(pose)
        touched = set(); hit_cells = set(); clear_cells = set()
        for angle, distance in zip(observation.scan_angles, observation.scan_ranges):
            if not np.isfinite(distance) or distance <= 0: continue
            theta = pose[2]+angle
            end = grid.cell((pose[0]+distance*np.cos(theta), pose[1]+distance*np.sin(theta)))
            cells = line_cells(start, end)
            has_hit = distance < observation.scan_max_range - .01
            for rc in cells[:-1] if has_hit else cells:
                r, c = map(int, rc)
                if 0 <= r < self.hits.shape[0] and 0 <= c < self.hits.shape[1]: clear_cells.add((r, c))
            r, c = end
            if has_hit and 0 <= r < self.hits.shape[0] and 0 <= c < self.hits.shape[1]: hit_cells.add((r, c))
        # One scan is one piece of evidence; many adjacent rays are not independent votes.
        clear_cells -= hit_cells
        for cell in clear_cells:
            self.clears[cell] = min(100, self.clears[cell]+1); self.hits[cell] = 0
            self.last[cell] = observation.timestamp; touched.add(cell)
            if self.clears[cell] >= self.confirmations: self.occupied[cell] = False
        for cell in hit_cells:
            self.hits[cell] = min(100, self.hits[cell]+1); self.clears[cell] = 0
            self.last[cell] = observation.timestamp; touched.add(cell)
            # A new positive obstacle is immediately conservative, clearing takes evidence.
            self.occupied[cell] = True
        # TTL expires evidence validity but does NOT silently clear unseen obstacles.
        grid.dynamic_blocked = binary_dilation(self.occupied, structure=self.structure)
        changed = np.argwhere(before != grid.dynamic_blocked)
        if len(changed): grid.version += 1
        return MapDelta(f'scan_{observation.timestamp:.6f}', observation.timestamp, grid.floor,
                        [tuple(map(int, p)) for p in changed], [bool(grid.dynamic_blocked[tuple(p)]) for p in changed])

    def recent_free(self, xy, timestamp):
        r, c = self.grid.cell(xy)
        if not (0 <= r < self.hits.shape[0] and 0 <= c < self.hits.shape[1]): return False
        return self.clears[r, c] >= self.confirmations and timestamp-self.last[r, c] <= self.ttl


class Breadcrumbs:
    def __init__(self, spacing=.08, max_distance=.8):
        self.points = []; self.spacing = spacing; self.max_distance = max_distance

    def add(self, xy):
        if not self.points or np.linalg.norm(np.asarray(xy)-self.points[-1]) >= self.spacing:
            self.points.append(np.asarray(xy).copy())

    def retreat(self, current, grid, observation, pose_yaw, robot):
        """Permit escape from soft inflation only with a fresh, direct rear scan.

        Never clear source static occupancy. The complete swept command also
        passes the physics backend's collision observation guard.
        """
        for point in reversed(self.points):
            delta = point-np.asarray(current); distance = np.linalg.norm(delta)
            if not .08 <= distance <= self.max_distance: continue
            r, c = grid.cell(point)
            if not (0 <= r < grid.free.shape[0] and 0 <= c < grid.free.shape[1] and grid.free[r, c]): continue
            angle = math.atan2(delta[1], delta[0])-pose_yaw
            differences = np.abs(np.arctan2(np.sin(observation.scan_angles-angle), np.cos(observation.scan_angles-angle)))
            cone = differences < .25
            if not cone.any() or np.min(observation.scan_ranges[cone]) < distance+robot.radius+robot.margin: continue
            # Static layer is checked independently because current cell may be
            # inside dynamic inflation, exactly the failure retreat addresses.
            original = grid.dynamic_blocked
            try:
                grid.dynamic_blocked = np.zeros_like(original)
                if segment_free(grid, current, point): return point
            finally: grid.dynamic_blocked = original
        return None


@dataclass
class DynamicEvent:
    time: float
    id: str
    action: str
    position: list[float]
    size: list[float]


class EventScheduler:
    """Scorer/simulator owned; never passed to navigator or Agent."""
    def __init__(self, events):
        self.events = sorted(events, key=lambda e: (e.time, e.id)); self.index = 0

    def apply(self, sim_time, physics_world):
        applied = []
        while self.index < len(self.events) and self.events[self.index].time <= sim_time:
            event = self.events[self.index]; self.index += 1
            physics_world.apply_event(event); applied.append(event.id)
        return applied
