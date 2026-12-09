"""Shared contracts. Coordinates are metres, Z-up, masks [row_y, col_x]."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Protocol
import hashlib
import json
import numpy as np


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass
class Entity:
    id: str
    label: str
    aliases: list[str] = field(default_factory=list)
    floor: str = '0'
    yaw: float | None = None
    version: int = 1
    source_objects: list[str] = field(default_factory=list)
    properties: dict = field(default_factory=dict)


@dataclass
class RobotProfile:
    name: str
    asset: str
    controller: str
    # Measured collision envelope in the nominal stance, not an assumed cylinder.
    footprint_xy: list[list[float]]
    height: float
    support_clearance: float
    model_hash: str
    mass_kg: float
    capabilities: dict = field(default_factory=dict)
    margin: float = 0.025
    privileged_low_level_state: bool = False
    body_inertias: dict = field(default_factory=dict)
    drive_geometry: dict = field(default_factory=dict)
    controller_hash: str = ''
    navigation_limits: dict = field(default_factory=dict)

    @property
    def radius(self):
        return float(np.linalg.norm(self.footprint_xy, axis=1).max())

    @property
    def fingerprint(self):
        return digest(asdict(self))

    def allows(self, kind, requirement):
        record = self.capabilities.get(kind, {})
        return bool(record.get('verified', False) and
                    all((float(v) >= float(record.get(k, float('inf'))) if k=='tread_m' else
                         float(record.get(k, -1)) >= float(v)) for k, v in requirement.items()))


@dataclass
class Floor:
    id: str
    z: float
    entity_ids: list[str]


@dataclass
class Connection:
    id: str
    kind: str
    from_floor: str
    to_floor: str
    entry: list[float]
    exit: list[float]
    requirements: dict
    geometry_ids: list[str] = field(default_factory=list)
    verified: bool = False


@dataclass
class GoalIntent:
    status: str
    expression: dict | None = None
    instruction: str = ''
    explanation: str = ''
    source: str = 'manual'


@dataclass
class GoalRegion:
    semantic: np.ndarray
    standable: np.ndarray
    reachable: np.ndarray
    floor: str
    version: str
    dependencies: set[str]
    status: str
    view_yaws: np.ndarray | None = None


@dataclass
class Grid:
    origin: tuple[float, float]
    resolution: float
    supported: np.ndarray
    static_blocked: np.ndarray
    floor: str = '0'
    z: float = 0.0
    dynamic_blocked: np.ndarray | None = None
    version: int = 0
    raw_obstacles: np.ndarray | None = None
    entity_blocked: np.ndarray | None = None

    def __post_init__(self):
        self.supported = np.asarray(self.supported, dtype=bool)
        self.static_blocked = np.asarray(self.static_blocked, dtype=bool)
        if self.dynamic_blocked is None:
            self.dynamic_blocked = np.zeros_like(self.supported)
        if self.supported.shape != self.static_blocked.shape:
            raise ValueError('Grid shapes differ')

    @property
    def free(self):
        free = self.supported & ~self.static_blocked & ~self.dynamic_blocked
        return free if self.entity_blocked is None else free & ~self.entity_blocked

    def cell(self, xy):
        c, r = np.floor((np.asarray(xy[:2]) - self.origin) / self.resolution).astype(int)
        return int(r), int(c)

    def xy(self, cell):
        r, c = cell
        return (self.origin[0] + (c + .5) * self.resolution,
                self.origin[1] + (r + .5) * self.resolution)

    def centers(self):
        r, c = np.indices(self.supported.shape)
        return self.origin[0] + (c + .5) * self.resolution, self.origin[1] + (r + .5) * self.resolution


@dataclass
class MapDelta:
    evidence_id: str
    observed_at: float
    floor: str
    cells: list[tuple[int, int]]
    occupied: list[bool]
    entity_ids: list[str] = field(default_factory=list)


@dataclass
class RoutePlan:
    cells: list[tuple[int, int]]
    waypoints: list[tuple[float, float]]
    goal: tuple[int, int] | None
    floor: str
    version: int
    selection_ms: float
    planning_ms: float
    reinitialized: bool
    connections: list[str] = field(default_factory=list)


@dataclass
class Observation:
    timestamp: float
    wheel_rates: tuple[float, float] | None
    imu_yaw_rate: float
    scan_angles: np.ndarray
    scan_ranges: np.ndarray
    scan_max_range: float
    contacts: dict
    # Navigation gets truth only when the configured condition explicitly permits it.
    oracle_pose: np.ndarray | None = None
    body_velocity: np.ndarray | None = None
    rgbd: Any = None


class SimulatorAdapter(Protocol):
    def reset(self, pose: list[float]) -> Observation: ...
    def observe(self) -> Observation: ...
    def step(self, linear: float, angular: float) -> Observation: ...
    def close(self): ...


def legacy_xy_mask_to_rc(mask):
    return np.asarray(mask).T.copy()


def habitat_to_zup(points):
    p = np.asarray(points)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)
