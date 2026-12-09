"""Connectivity-preserving budget baseline using the existing policy codec.

The graph nodes are exact 4-connected free-space components inside each tile.
Edges correspond to real free-cell portals across tile boundaries. A terminal
backbone minimizes restored mixed tiles, and graph articulation/bridge tiles
are retained next. This is a deterministic heuristic, not optimal compression.
No dynamic event or future obstacle is accepted by this module.
"""
from collections import defaultdict
import heapq
import math
import time
import numpy as np
from scipy.ndimage import label
from .compression import compress


def navigation_metadata(metadata):
    """Remove only catalog fields unused by the current navigation consumers.

    Entity.source_objects is build provenance; Entity.properties is currently
    not consulted by region grounding, planning, or policy loading. Their
    dataclass defaults support reload. All other fields, robot data, source map
    hash, footprint geometry, and cross-floor connections remain identical.
    This shared codec preparation does not rank entities or use any task/event.
    """
    result=dict(metadata)
    result['catalog']={eid:{key:value for key,value in entity.items()
                           if key not in {'source_objects','properties'}}
                       for eid,entity in metadata['catalog'].items()}
    return result


def route_priorities_from_paths(grid, paths):
    """Common fixed-route tier plus independently timed counterfactual bypasses.

    The ordinary route baseline does not pay for bypass searches it never uses.
    Path grounding/selection costs are recorded separately by the runner.
    """
    from scipy.ndimage import binary_dilation
    from .planning import astar
    began=time.perf_counter()
    route={tuple(map(int,p)) for path in paths for p in path}
    def widen(cells):
        mask=np.zeros(grid.free.shape,bool)
        for p in cells:mask[p]=True
        return [tuple(map(int,p)) for p in np.argwhere(binary_dilation(mask,iterations=2) & grid.free)]
    primary=widen(route);route_ms=(time.perf_counter()-began)*1000
    began=time.perf_counter();alternatives=set()
    for path in paths:
        if len(path)<6:continue
        for fraction in (.25,.5,.75):
            blocked=grid.free.copy();r,c=path[int((len(path)-1)*fraction)]
            blocked[max(0,r-1):r+2,max(0,c-1):c+2]=False
            alternatives.update(astar(blocked,tuple(path[0]),tuple(path[-1])))
    detour=widen(alternatives-route)
    return {'route':primary,'detour':detour,'route_build_ms':route_ms,
        'detour_build_ms':(time.perf_counter()-began)*1000,
        'provenance':'frozen_static_task_paths_counterfactual_alternatives_no_future_events'}


def tile_component_graph(free, tile=4):
    free = np.asarray(free, bool)
    node_grid = np.full(free.shape, -1, np.int32)
    node_tiles = []
    mixed = {}
    for r in range(0, free.shape[0], tile):
        for c in range(0, free.shape[1], tile):
            block = free[r:r+tile, c:c+tile]
            components, count = label(block)
            rc = (r//tile, c//tile)
            mixed[rc] = bool(block.any() and not block.all())
            for component in range(1, count+1):
                node = len(node_tiles)
                node_tiles.append(rc)
                view = node_grid[r:r+tile, c:c+tile]
                view[components == component] = node
    graph = [set() for _ in node_tiles]
    # 4-connectivity matches RegionCompiler's reachability labels. Diagonal
    # movements never connect components that lack an orthogonal free passage.
    for first, second in [(node_grid[:-1,:], node_grid[1:,:]),
                          (node_grid[:,:-1], node_grid[:,1:])]:
        keep = (first >= 0) & (second >= 0) & (first != second)
        for u,v in np.unique(np.stack([first[keep],second[keep]],axis=1),axis=0):
            graph[int(u)].add(int(v)); graph[int(v)].add(int(u))
    return node_grid, node_tiles, graph, mixed


def articulation_and_bridges(graph):
    """Iterative Tarjan traversal, avoiding recursion depth on large floorplans."""
    n = len(graph)
    discovered = [-1]*n; low = [-1]*n; parent = [-1]*n; children = [0]*n
    articulation, bridges = set(), set()
    tick = 0
    for root in range(n):
        if discovered[root] >= 0: continue
        discovered[root] = low[root] = tick; tick += 1
        stack = [(root, iter(sorted(graph[root])))]
        while stack:
            u, edges = stack[-1]
            try: v = next(edges)
            except StopIteration:
                stack.pop()
                p = parent[u]
                if p < 0:
                    if children[u] > 1: articulation.add(u)
                else:
                    low[p] = min(low[p], low[u])
                    if parent[p] >= 0 and low[u] >= discovered[p]: articulation.add(p)
                    if low[u] > discovered[p]: bridges.add(tuple(sorted((u,p))))
                continue
            if discovered[v] < 0:
                parent[v] = u; children[u] += 1
                discovered[v] = low[v] = tick; tick += 1
                stack.append((v, iter(sorted(graph[v]))))
            elif v != parent[u]: low[u] = min(low[u], discovered[v])
    return articulation, bridges


def _minimum_detail_path(graph, node_tiles, mixed, sources, target):
    distance = {s:0. for s in sources}; parent = {}
    queue = [(0.,s) for s in sorted(sources)]; heapq.heapify(queue)
    while queue:
        d,u = heapq.heappop(queue)
        if d != distance[u]: continue
        if u == target:
            path = [u]
            while path[-1] in parent: path.append(parent[path[-1]])
            return path[::-1]
        for v in sorted(graph[u]):
            # Full-free tiles survive the coarse representation without detail.
            # A tiny positive tie-break prefers a shorter graph path at equal
            # restoration cost; it is not a physical path-length estimator.
            new = d + int(mixed[node_tiles[v]]) + 1e-4
            if new < distance.get(v, math.inf):
                distance[v] = new; parent[v] = u; heapq.heappush(queue,(new,v))
    return []


def connectivity_priorities(grid, terminal_pairs, tile=4):
    started = time.perf_counter()
    node_grid, node_tiles, graph, mixed = tile_component_graph(grid.free,tile)
    articulation, bridges = articulation_and_bridges(graph)
    critical_nodes = articulation | {u for edge in bridges for u in edge}
    terminals = set()
    for pair in terminal_pairs:
        for cell in pair:
            r,c = map(int,cell)
            if 0 <= r < node_grid.shape[0] and 0 <= c < node_grid.shape[1] and node_grid[r,c] >= 0:
                terminals.add(int(node_grid[r,c]))
    backbone = set()
    for target in sorted(terminals):
        if target in backbone: continue
        path = _minimum_detail_path(graph,node_tiles,mixed,backbone,target) if backbone else []
        backbone.update(path or [target])
    primary_tiles = {node_tiles[u] for u in backbone if mixed[node_tiles[u]]}
    secondary_tiles = {node_tiles[u] for u in critical_nodes if mixed[node_tiles[u]]} - primary_tiles

    def cells(tiles):
        result=[]
        for r,c in sorted(tiles):
            block=grid.free[r*tile:(r+1)*tile,c*tile:(c+1)*tile]
            result.extend((int(rr+r*tile),int(cc+c*tile)) for rr,cc in np.argwhere(block))
        return result

    return {'primary':cells(primary_tiles),'secondary':cells(secondary_tiles),
        'primary_tiles':[list(x) for x in sorted(primary_tiles)],
        'secondary_tiles':[list(x) for x in sorted(secondary_tiles)],
        'nodes':len(graph),'edges':sum(len(x) for x in graph)//2,
        'articulation_nodes':len(articulation),'bridge_edges':len(bridges),
        'terminal_nodes':len(terminals),'build_ms':(time.perf_counter()-started)*1000,
        'provenance':'static_tile_components_portals_terminal_backbone_no_future_events',
        'algorithm':'minimum_detail_terminal_backbone_then_articulation_bridge_tiles'}


def compress_connectivity(grid, metadata, ratio, priorities, tile=4):
    """Use the same codec, fallback, refinement and real-byte accounting.

The existing two-level ranking is reused with connectivity backbone tiles in
the primary tier and articulation/bridge tiles in the secondary tier. It does
not receive the route-detour method's simulated blockages or evaluation events.
"""
    data, stats = compress(grid,metadata,ratio,'route_detour',
                           priorities['primary'],priorities['secondary'],tile)
    stats = dict(stats,strategy='connectivity',
                 ranking='terminal_backbone_then_articulation_and_bridge_tiles',
                 codec_and_geometry_refinement='identical_to_three_existing_baselines')
    return data,stats


def mask_overlap(prediction, reference):
    prediction, reference = np.asarray(prediction,bool),np.asarray(reference,bool)
    tp=int((prediction & reference).sum()); pred=int(prediction.sum()); ref=int(reference.sum())
    union=int((prediction | reference).sum())
    return {'predicted_cells':pred,'reference_cells':ref,'intersection_cells':tp,
        'false_positive_cells':pred-tp,'false_negative_cells':ref-tp,
        'precision':tp/pred if pred else None,'recall':tp/ref if ref else None,
        'iou':tp/union if union else 1.,'both_empty':not union}


def freeze_obstacle_events(grid, paths, seed=20261113, radius_m=.25):
    """Deterministic offline obstacle reveal, frozen before method evaluation.

The radius is already in configuration-space units. Cases without a meaningful
route remain explicitly untestable; no case is selected by method performance.
The compressor never receives this output. This is not a sensing experiment.
"""
    rng=np.random.default_rng(seed); events={}
    x,y=grid.centers()
    for task_id,path in paths:
        if len(path)<6:
            events[task_id]={'status':'no_meaningful_reference_route','cells':[]}
            continue
        lo=max(2,len(path)//4); hi=max(lo+1,min(len(path)-2,3*len(path)//4+1))
        index=int(rng.integers(lo,hi)); center=grid.xy(path[index])
        mask=(x-center[0])**2+(y-center[1])**2<=radius_m**2
        events[task_id]={'status':'frozen','cells':np.argwhere(mask).astype(int).tolist(),
            'center_xy':list(center),'radius_cspace_m':radius_m,'reference_fraction':index/(len(path)-1)}
    return {'seed':seed,'source':'offline_observed_cspace_obstacle_reveal_not_physical_sensing','events':events}
