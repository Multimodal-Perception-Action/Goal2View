"""Goal-set Dijkstra selection, A*, and fixed-goal D* Lite with corner checks."""
from collections import defaultdict
import heapq
import math
import time
import numpy as np
from .types import RoutePlan


def neighbors(free, u):
    r, c = u
    if not (0 <= r < free.shape[0] and 0 <= c < free.shape[1] and free[r, c]): return
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        v = r+dr, c+dc
        if not (0 <= v[0] < free.shape[0] and 0 <= v[1] < free.shape[1] and free[v]): continue
        if dr and dc and (not free[r+dr, c] or not free[r, c+dc]): continue
        yield v, math.hypot(dr, dc)


def reconstruct(parent, goal):
    path = [goal]
    while path[-1] in parent: path.append(parent[path[-1]])
    return path[::-1]


def astar(free, start, goal):
    start, goal = tuple(start), tuple(goal)
    if not all(0 <= p[0] < free.shape[0] and 0 <= p[1] < free.shape[1] and free[p] for p in (start, goal)): return []
    dist, parent, heap = {start: 0.}, {}, [(math.dist(start, goal), 0., start)]
    while heap:
        _, g, u = heapq.heappop(heap)
        if g != dist.get(u): continue
        if u == goal: return reconstruct(parent, goal)
        for v, cost in neighbors(free, u):
            if g+cost < dist.get(v, math.inf):
                dist[v], parent[v] = g+cost, u
                heapq.heappush(heap, (g+cost+math.dist(v, goal), g+cost, v))
    return []


def multi_source_goals(free, goals, start):
    """Compute exact shortest distance to the whole goal set (never one centroid)."""
    dist = np.full(free.shape, np.inf)
    parent, owners, heap = {}, {}, []
    for row in np.argwhere(goals & free):
        u = tuple(map(int, row)); dist[u] = 0.; owners[u] = u
        heap.append((0., u))
    heapq.heapify(heap)
    while heap:
        g, u = heapq.heappop(heap)
        if g != dist[u]: continue
        if u == tuple(start):
            path = [u]
            while path[-1] in parent: path.append(parent[path[-1]])
            return owners[u], path, dist
        for v, cost in neighbors(free, u):
            if g+cost < dist[v]:
                dist[v] = g+cost; parent[v] = u; owners[v] = owners[u]
                heapq.heappush(heap, (g+cost, v))
    return None, [], dist


class DStarLite:
    """Koenig/Likhachev D* Lite; integer priorities avoid floating equality drift.

    Symmetric immutable grid topology includes blocked vertices, so all cost
    increases/decreases update their predecessors. A change updates a 3x3 halo
    because diagonal feasibility also depends on the two orthogonal cells.
    """
    SCALE = 1000000

    def __init__(self, free, start, goal):
        self.free = np.array(free, bool, copy=True)
        self.start = self.last_start = tuple(start); self.goal = tuple(goal)
        self.g = defaultdict(lambda: math.inf); self.rhs = defaultdict(lambda: math.inf)
        self.km = 0; self.heap = []; self.queued = {}; self.expansions = 0
        self.rhs[self.goal] = 0; self.push(self.goal)

    def heuristic(self, a, b):
        dr, dc = abs(a[0]-b[0]), abs(a[1]-b[1])
        return min(dr, dc)*1414213 + abs(dr-dc)*self.SCALE

    def topology(self, u):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                v = u[0]+dr, u[1]+dc
                if (dr or dc) and 0 <= v[0] < self.free.shape[0] and 0 <= v[1] < self.free.shape[1]: yield v

    def edges(self, u):
        for v, cost in neighbors(self.free, u): yield v, 1414214 if cost > 1 else self.SCALE

    def key(self, u):
        value = min(self.g[u], self.rhs[u]); return value+self.heuristic(self.start, u)+self.km, value

    def push(self, u):
        key = self.key(u); self.queued[u] = key; heapq.heappush(self.heap, (*key, u))

    def top(self):
        while self.heap and self.queued.get(self.heap[0][2]) != self.heap[0][:2]: heapq.heappop(self.heap)
        return self.heap[0][:2] if self.heap else (math.inf, math.inf)

    def update_vertex(self, u):
        if u != self.goal: self.rhs[u] = min((c+self.g[v] for v, c in self.edges(u)), default=math.inf)
        self.queued.pop(u, None)
        if self.g[u] != self.rhs[u]: self.push(u)

    def update(self, free, start):
        start = tuple(start)
        self.km += self.heuristic(self.last_start, start)
        self.start = self.last_start = start
        changed = np.argwhere(self.free != free)
        self.free = np.array(free, bool, copy=True)
        affected = set()
        for a in changed:
            u = tuple(map(int, a)); affected.add(u); affected.update(self.topology(u))
        for u in sorted(affected): self.update_vertex(u)
        return len(affected)

    def solve(self, limit=1000000):
        count = 0
        while self.top() < self.key(self.start) or self.rhs[self.start] != self.g[self.start]:
            if count >= limit: raise TimeoutError('D* Lite expansion limit')
            if not self.heap: raise RuntimeError('Inconsistent empty queue')
            a, b, u = heapq.heappop(self.heap)
            if self.queued.get(u) != (a, b): continue
            self.queued.pop(u, None)
            if (a, b) < self.key(u): self.push(u)
            elif self.g[u] > self.rhs[u]:
                self.g[u] = self.rhs[u]
                for p in self.topology(u): self.update_vertex(p)
            else:
                self.g[u] = math.inf; self.update_vertex(u)
                for p in self.topology(u): self.update_vertex(p)
            count += 1
        self.expansions += count
        if not self.free[self.start] or not self.free[self.goal] or not math.isfinite(self.g[self.start]): return []
        path, seen = [self.start], {self.start}
        while path[-1] != self.goal:
            value, v = min(((c+self.g[v], v) for v, c in self.edges(path[-1])), default=(math.inf, None))
            if v is None or v in seen or value != self.g[path[-1]]: raise RuntimeError('Invalid D* path')
            seen.add(v); path.append(v)
        return path


class RegionPlanner:
    def __init__(self): self.search = None; self.rebuilds = 0

    def plan(self, grid, region, start):
        t = time.perf_counter()
        goal, _, _ = multi_source_goals(grid.free, region.standable, start)
        selection = (time.perf_counter()-t)*1000
        t = time.perf_counter()
        reset = goal is not None and (self.search is None or self.search.goal != goal or self.search.free.shape != grid.free.shape)
        if goal is None: path = []
        else:
            if reset: self.search = DStarLite(grid.free, start, goal); self.rebuilds += 1
            else: self.search.update(grid.free, start)
            path = self.search.solve()
        return RoutePlan(path, [grid.xy(p) for p in path], goal, grid.floor, grid.version,
                         selection, (time.perf_counter()-t)*1000, reset)
