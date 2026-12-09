"""One navigation decision, with bounded checks backed by local observations."""
from dataclasses import dataclass, replace
import math
from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
import numpy as np
import shapely

from .geometry import GeometryStore
from .localization import wrap
from .planning import astar
from .regions import RegionCompiler, dependencies
from .types import MapDelta


@dataclass(frozen=True)
class Check:
    id: str
    floor: str
    xy: tuple[float, float]
    yaw: float
    cells: tuple[tuple[int, int], ...] = ()
    entity: str | None = None
    # A public hypothesis, not an observed or scheduled event position.
    alternative_xy: tuple[float, float] | None = None


@dataclass(frozen=True)
class Finding:
    check_id: str
    frame_id: str
    time: float
    view: tuple[float, float, float]
    state: str
    coverage: float = 0.
    xy: tuple[float, float] | None = None
    floor: str | None = None
    pose_verified: bool = False


@dataclass
class Revision:
    entity: str
    before: tuple[float, float]
    after: tuple[float, float]
    evidence: tuple[str, ...]
    geometry_version: int


def route_length(grid, path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:])) * grid.resolution


class RouteProgress:
    def __init__(self):
        self.sequence = 0
        self.travelled = 0.
        self.last = None
        self.on_route = 0.
        self.points = np.empty((0, 2))
        self.arc = np.zeros(1)

    def set_route(self, route):
        self.sequence += 1
        self.on_route = 0.
        self.points = np.asarray(route.waypoints, float).reshape(-1, 2)
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]

    def observe(self, pose, waypoint_index, track=True):
        point = np.asarray(pose[:2], float)
        if self.last is not None:
            change = float(np.linalg.norm(point - self.last))
            # Do not count a localization jump as movement.
            if change <= .3:
                self.travelled += change
        self.last = point.copy()
        if track and len(self.points) > 1:
            i = max(0, min(waypoint_index - 1, len(self.points) - 2))
            vector = self.points[i + 1] - self.points[i]
            norm = float(vector @ vector)
            t = float(np.clip((point - self.points[i]) @ vector / norm, 0., 1.)) if norm else 0.
            if np.linalg.norm(point - (self.points[i] + t * vector)) <= .25:
                self.on_route = max(self.on_route, self.arc[i] + t * (self.arc[i + 1] - self.arc[i]))
        return {'route_version': self.sequence, 'travelled_m': self.travelled,
                'completed_route_m': float(self.on_route),
                'remaining_route_m': float(self.arc[-1] - self.on_route) if len(self.points) else None}


class Revalidation:
    """State shared by live navigation and the paired replay harness."""
    def __init__(self, checks, observe: Callable, policy='decision', max_checks=3,
                 max_approach_m=4., view_timeout_s=2., alternatives=()):
        if policy not in {'periodic', 'union', 'decision'} or max_checks < 1:
            raise ValueError('Invalid revalidation policy')
        self.checks = tuple(sorted(checks, key=lambda c: c.id))
        if len({c.id for c in self.checks}) != len(self.checks):
            raise ValueError('Duplicate check IDs')
        self.observe = observe
        self.policy, self.max_checks = policy, max_checks
        self.max_approach_m, self.view_timeout_s = max_approach_m, view_timeout_s
        self.revisions, self.log = [], []
        self.history = defaultdict(list)
        self.completed = set()
        self.last_checks = {}
        self.active = None
        self.inspect_since = None
        self.next_periodic = None
        self.episode = False
        self.missing_entities = set()
        self.alternatives = tuple(alternatives)

    def target_ids(self,intent):
        return set().union(*(dependencies(expr) for expr in (intent.expression,*self.alternatives)))

    def compile(self, compiler, grid, start, intent, visibility=None):
        from .planning import RegionPlanner
        rows=[]
        for expr in (intent.expression,*self.alternatives):
            current=replace(intent,expression=expr)
            region=compiler.compile(current,grid,start)
            if region.dependencies & self.missing_entities:
                region.standable[:]=region.reachable[:]=False
                region.status='goal_pending_reacquisition'
            if visibility:
                visibility.restrict(compiler.bundle,region,grid)
            if not self.alternatives:
                return region
            plan=RegionPlanner().plan(grid,region,start)
            rows.append(((not plan.cells,route_length(grid,plan.cells),tuple(sorted(region.dependencies))),region,current))
        _,region,current=min(rows,key=lambda row:row[0])
        compiler.active_intent=current
        return region

    @staticmethod
    def center(bundle, entity):
        p = GeometryStore(bundle).footprint(entity)
        return p.centroid.x, p.centroid.y

    @staticmethod
    def translate(bundle, entity, before, after):
        transform = np.eye(4)
        transform[:2, 3] = np.subtract(after, before)
        bundle.revise_entity(entity, transform)

    @staticmethod
    def movable_mask(bundle, grid, robot):
        x, y = grid.centers()
        points = shapely.points(x, y)
        mask = np.zeros_like(grid.free)
        geometry = GeometryStore(bundle)
        for entity in bundle.entities:
            if entity.floor == grid.floor and entity.properties.get('movable'):
                shape = geometry.footprint(entity.id)
                mask |= shapely.distance(points, shape) <= robot.radius + robot.margin + grid.resolution / math.sqrt(2.)
        return mask

    def eligible(self, grid, start, pose, intent, route, now=None):
        target_ids = self.target_ids(intent)
        route_cells = set(route.cells) if route else set()
        options = []
        for check in self.checks:
            if check.floor != grid.floor or check.id in self.completed:
                continue
            if now is not None and now < self.last_checks.get(check.id,-np.inf):
                continue
            if self.policy != 'periodic' and check.entity and check.entity not in target_ids:
                continue
            path = astar(grid.free, start, grid.cell(check.xy))
            if not path:
                continue
            distance = route_length(grid, path)
            if distance > self.max_approach_m:
                continue
            cost = distance / .18 + abs(wrap(check.yaw - pose[2])) / .6 + self.view_timeout_s
            options.append((check, path, cost, bool(route_cells.intersection(check.cells))))
        return options

    def decision(self, check, states, compiler, grid, intent, start):
        outcomes = []
        for value in states:
            trial = deepcopy(grid)
            if check.entity:
                bundle = deepcopy(compiler.bundle)
                if value is not None:
                    before = Revalidation.center(bundle, check.entity)
                    Revalidation.translate(bundle, check.entity, before, value)
                # Replace only the footprint layer of registered movable entities.
                movable = Revalidation.movable_mask(bundle, trial, compiler.profile)
                derived = RegionCompiler(bundle, compiler.profile)
                trial.entity_blocked = movable
            else:
                derived = RegionCompiler(compiler.bundle, compiler.profile)
                for cell in check.cells:
                    if 0 <= cell[0] < trial.free.shape[0] and 0 <= cell[1] < trial.free.shape[1]:
                        trial.dynamic_blocked[cell] = bool(value)
            from .planning import RegionPlanner
            region = self.compile(derived,trial,start,intent)
            plan = RegionPlanner().plan(trial, region, start)
            outcomes.append((bool(plan.cells),(region.dependencies,plan.goal),route_length(trial,plan.cells)))
        a, b = outcomes
        rank = 3 if a[0] != b[0] else 2 if a[0] and a[1] != b[1] else 1 if a[0] and abs(a[2]-b[2]) >= .25 else 0
        return rank

    def select(self, grid, start, pose, intent, route, compiler, now=None):
        ranked = []
        for check, path, cost, relevant in self.eligible(grid, start, pose, intent, route, now):
            states = (None, check.alternative_xy) if check.entity else (False, True)
            impact = self.decision(check, states, compiler, grid, intent, start) if self.policy == 'decision' else 0
            key = (-impact, cost, check.id) if self.policy == 'decision' else (
                (not relevant and not check.entity, cost, check.id) if self.policy == 'union' else (check.id,))
            ranked.append((key, check, path, impact))
        if not ranked:
            return None
        _, check, path, impact = min(ranked, key=lambda row: row[0])
        return check, path, impact

    def rollback(self, revision, compiler, grid):
        if not self.revisions or self.revisions[-1] != revision:
            raise ValueError('Only the latest geometry revision can be rolled back')
        self.translate(compiler.bundle, revision.entity, revision.after, revision.before)
        compiler.invalidate([revision.entity])
        grid.entity_blocked=self.movable_mask(compiler.bundle,grid,compiler.profile)
        grid.version+=1
        self.revisions.pop()
        self.log.append({'status':'rolled_back', 'entity': revision.entity,
                         'geometry_version': compiler.bundle.metadata['geometry_version']})

    def confirm(self, check, finding, compiler, grid, now):
        if (finding.check_id != check.id or finding.floor != grid.floor or
                not 0. <= now - finding.time <= 2. or not finding.pose_verified):
            return 'unknown', []
        if finding.state not in {'blocked','clear','present','absent','moved'}:
            return 'unknown', []
        if finding.state in {'clear','absent'} and finding.coverage < .8:
            return 'unknown', []
        history = self.history[check.id]
        if any(f.frame_id == finding.frame_id for f in history):
            return 'unknown', []
        history.append(finding)
        if finding.state == 'present' and check.entity in self.missing_entities:
            self.missing_entities.remove(check.entity)
            return 'present', [check.entity]
        if finding.state not in {'moved','absent'}:
            return finding.state, []
        independent = [f for f in history[:-1] if f.state == finding.state and
                       0. <= finding.time - f.time <= 4. and
                       (math.dist(f.view[:2], finding.view[:2]) >= .05 or
                        abs(wrap(f.view[2] - finding.view[2])) >= .08)]
        if finding.state == 'absent':
            if independent and check.entity:
                self.missing_entities.add(check.entity)
                return 'absent', [check.entity]
            return 'unknown', []
        if not check.entity or finding.xy is None or not all(math.isfinite(x) for x in finding.xy):
            return 'unknown', []
        corroborate = next((f for f in reversed(independent) if f.xy and math.dist(f.xy, finding.xy) <= .06), None)
        if corroborate is None or not compiler.bundle.entity(check.entity).properties.get('movable'):
            return 'unknown', []
        before = self.center(compiler.bundle, check.entity)
        if math.dist(before, finding.xy) < .10:
            return 'present', []
        self.translate(compiler.bundle, check.entity, before, finding.xy)
        self.missing_entities.discard(check.entity)
        revision = Revision(check.entity, before, finding.xy, (corroborate.frame_id, finding.frame_id),
                            compiler.bundle.metadata['geometry_version'])
        self.revisions.append(revision)
        return 'moved', [check.entity]

    def tick(self, grid, start, pose, intent, route, compiler, obs, trigger, scan_evidence=None):
        """Return a coordinate path/scan heading and any proven semantic change."""
        now = obs.timestamp
        if self.next_periodic is None:
            self.next_periodic = now + 2.
        if not trigger and self.active is None and self.episode:
            self.episode = False
            self.completed.clear()
            self.history.clear()
        if self.active is None:
            if not trigger or len(self.completed) >= self.max_checks:
                return None, None
            if self.policy == 'periodic' and now < self.next_periodic:
                return None, None
            self.episode = True
            selected = self.select(grid, start, pose, intent, route, compiler, now)
            if selected is None:
                return None, None
            self.active, _, impact = selected
            self.inspect_since = None
            self.log.append({'check':self.active.id, 'status':'selected', 'time':now, 'impact':impact,
                             'floor':grid.floor,'map_version':grid.version,
                             'viewpoint':self.active.xy,'entity':self.active.entity})
        check = self.active
        path = astar(grid.free, start, grid.cell(check.xy))
        if not path:
            self.finish(check, now, 'view_unreachable')
            return None, None
        if math.dist(pose[:2], check.xy) > .10:
            return (path, None), None
        if self.inspect_since is None:
            self.inspect_since = now
        age = now - self.inspect_since
        # Two view directions at the same stance provide different visibility.
        yaw = wrap(check.yaw + (.12 if age >= self.view_timeout_s/2 else 0.))
        finding = None
        if abs(wrap(yaw - pose[2])) <= .07:
            finding = self.observe(check, obs, pose, compiler.bundle)
            if finding is None and check.cells and scan_evidence is not None:
                cells = [c for c in check.cells if 0 <= c[0] < grid.free.shape[0] and 0 <= c[1] < grid.free.shape[1]]
                clear = sum(scan_evidence.recent_free(grid.xy(c),now) for c in cells)
                # A range hit lands just in front of an authored door plane.
                # Admit its adjacent cell along the view ray.
                near=set(cells)
                for cell in cells:
                    xy=np.asarray(grid.xy(cell))
                    near.add(grid.cell(xy-np.array([math.cos(check.yaw),math.sin(check.yaw)])*grid.resolution))
                blocked = any(scan_evidence.occupied[c] and now-scan_evidence.last[c]<=.3 for c in near
                              if 0<=c[0]<grid.free.shape[0] and 0<=c[1]<grid.free.shape[1])
                coverage = clear / len(check.cells)
                state = 'blocked' if blocked else 'clear' if coverage>=.8 else 'unknown'
                finding = Finding(check.id,f'scan_{now:.6f}',now,tuple(pose),state,coverage,
                                  floor=grid.floor,pose_verified=True)
        if finding:
            state, ids = self.confirm(check, finding, compiler, grid, now)
            if state != 'unknown':
                self.finish(check, now, state, finding.frame_id)
                # Grid evidence is read from the existing scan overlay. Only a
                # corroborated entity revision invalidates semantic queries.
                return None, MapDelta(finding.frame_id, now, grid.floor, [], [], ids)
        if age > self.view_timeout_s:
            self.finish(check, now, 'unknown')
            return None, None
        return (path, yaw), None

    def finish(self, check, now, status, evidence=None):
        self.log.append({'check':check.id,'status':status,'time':now,'evidence':evidence})
        self.completed.add(check.id)
        self.last_checks[check.id]=now+(30. if status in {'blocked','clear','moved','present','absent'} else 12.)
        self.active = None
        self.inspect_since = None
        self.next_periodic = now + 2.

    def has_semantic_trigger(self, observation, pose, compiler, intent, floor):
        for check in self.checks:
            if not check.entity or check.floor != floor or check.id in self.completed:
                continue
            if check.entity not in self.target_ids(intent):
                continue
            observed = self.observe(check,observation,pose,compiler.bundle)
            if observed and (observed.state == 'moved' or
                             (observed.state == 'present' and check.entity in self.missing_entities) or
                             (observed.state == 'absent' and observed.coverage >= .8)):
                return True
        return False
