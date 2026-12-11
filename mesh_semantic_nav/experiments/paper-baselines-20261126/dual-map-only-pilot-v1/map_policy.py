"""Pure map consumer. Coordinates use Habitat's Y-up convention, in metres."""
import json
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def wrap(angle):
    return (angle + math.pi) % (2*math.pi) - math.pi


class Travel:
    def __init__(self, folder):
        self.folder = folder
        with np.load(folder/"travel.npz", allow_pickle=False) as data:
            self.xyz = data["pts"]
            edges = data["edges"]
            self.origin = data["origin"]
            self.res, self.step, self.turn = map(float, (data["res"], data["step"], data["turn"]))
            self.camera = data["camera"]
        self.tree = cKDTree(self.xyz)
        cells = np.floor((self.xyz[:, [0,2]]-self.origin)/self.res).astype("i4")
        a, b = edges.T
        weight = np.linalg.norm(self.xyz[a]-self.xyz[b], axis=1)
        self.graph = coo_matrix((np.r_[weight, weight], (np.r_[a,b], np.r_[b,a])),
                                shape=(len(cells), len(cells))).tocsr()
        delta = cells[b]-cells[a]
        codes = 3*delta[:,0]+delta[:,1]+4
        self.neighbors = np.full((len(cells), 9), -1, dtype="i4")
        self.neighbors[a, codes] = b
        self.neighbors[b, 8-codes] = a
        self.cells = cells
        self.categories = {}

    def cell(self, pos):
        return (math.floor((pos[0]-self.origin[0])/self.res),
                math.floor((pos[2]-self.origin[1])/self.res))

    def localize(self, pos):
        distance, index = self.tree.query(pos, k=1)
        if distance > 1.7*self.res:
            return None
        cell = self.cell(pos)
        if tuple(self.cells[index]) != cell:
            for i in self.tree.query_ball_point(pos, 1.7*self.res):
                if tuple(self.cells[i]) == cell:
                    if tuple(self.cells[index]) != cell or np.linalg.norm(self.xyz[i]-pos)<distance:
                        index, distance = i, np.linalg.norm(self.xyz[i]-pos)
        return int(index)

    def walk(self, pos, end, node):
        """Traverse graph edges in exactly the cells crossed by this horizontal segment."""
        if node is None:
            return None
        source = np.array([pos[0],pos[2]], dtype=float)
        if self.cell(pos) != tuple(self.cells[node]):
            source = self.xyz[node,[0,2]].astype(float)
        dest = np.array([end[0],end[2]], dtype=float)
        dx, dz = dest-source
        x,z = self.cells[node]
        goal_x, goal_z = self.cell(end)
        sx, sz = int(np.sign(dx)), int(np.sign(dz))
        tx = (self.origin[0]+(x+(sx>0))*self.res-source[0])/dx if sx else math.inf
        tz = (self.origin[1]+(z+(sz>0))*self.res-source[1])/dz if sz else math.inf
        stepx = self.res/abs(dx) if sx else math.inf
        stepz = self.res/abs(dz) if sz else math.inf
        for _ in range(abs(goal_x-x)+abs(goal_z-z)+1):
            if x == goal_x and z == goal_z:
                return int(node)
            cross_x = x != goal_x and (z == goal_z or tx <= tz+1e-9)
            cross_z = z != goal_z and (x == goal_x or tz <= tx+1e-9)
            vx, vz = sx*cross_x, sz*cross_z
            if not (vx or vz):
                return None
            node = self.neighbors[node, 3*vx+vz+4]
            if node < 0:
                return None
            x += vx
            z += vz
            if cross_x:
                tx += stepx
            if cross_z:
                tz += stepz
        return None

    def targets(self, category):
        if category not in self.categories:
            if not category or not all(c.isalnum() or c == "_" for c in category):
                raise ValueError("invalid category")
            with np.load(self.folder/(category+".npz"), allow_pickle=False) as f:
                pts, owners = f["pts"], f["owners"]
                samples = dict(zip(map(int,f["ids"]), f["samples"]))
                visible = np.unpackbits(f["mask"], axis=1).astype(bool)
            cells = {}
            for i, point in enumerate(pts):
                cells.setdefault(self.cell(point), []).append(i)
            err, anchors = self.tree.query(pts)
            if len(err) and np.max(err)>.003:
                raise ValueError("semantic/travel coordinate mismatch")
            self.categories[category] = pts, owners, samples, visible, cells, anchors
        return self.categories[category]


class Policy:
    def __init__(self, graph, category):
        self.g = graph
        self.pts,self.owners,self.samples,self.visible,self.cells,self.anchors = graph.targets(category)
        self.history, self.rejected, self.trace = {}, set(), []
        self.route = self.goal = self.last_forward = self.reason = None
        self.plans = self.stalls = self.checks = 0
        self.last_check = None

    def reject(self, ids):
        for i in ids:
            x,z = self.g.cell(self.pts[i])
            for dx in (-1,0,1):
                for dz in (-1,0,1):
                    for j in self.cells.get((x+dx,z+dz), ()):
                        if abs(self.pts[i,1]-self.pts[j,1])<.12:
                            self.rejected.add(j)
        self.route = None

    def plan(self, pos, node):
        self.plans += 1
        if node is None or not len(self.pts):
            self.reason = "outside_map" if node is None else "empty_category_region"
            return False
        dist, pred = dijkstra(self.g.graph, indices=node, return_predecessors=True)
        costs = dist[self.anchors].copy()
        if self.rejected:
            costs[list(self.rejected)] = np.inf
        self.goal = int(np.argmin(costs))
        if not np.isfinite(costs[self.goal]):
            self.reason = "no_remaining_reachable_goal"
            return False
        chain = [int(self.anchors[self.goal])]
        while chain[-1] != node:
            chain.append(int(pred[chain[-1]]))
        chain.reverse()
        self.route = self.g.xyz[chain]
        self.route_i = 0
        self.trace.append(dict(object=int(self.owners[self.goal]), endpoint=self.pts[self.goal].tolist(),
                               graph_distance=float(costs[self.goal])))
        return True

    def act(self, pos, yaw):
        g = self.g
        cell = g.cell(pos)
        near = [i for i in self.cells.get(cell, ()) if i not in self.rejected and abs(self.pts[i,1]-pos[1])<=.12]
        if near:
            i = min(near, key=lambda j:abs(self.pts[j,1]-pos[1]))
            eye,hfov,vfov = g.camera
            rays = self.samples[int(self.owners[i])]-pos-[0,eye,0]
            angles = np.arctan2(rays[:,2], rays[:,0])
            da = wrap(angles-yaw)
            depth = np.linalg.norm(rays[:,[0,2]],axis=1)*np.cos(da)
            v = np.arctan2(rays[:,1], np.maximum(depth,1e-6))
            count = int(np.count_nonzero(self.visible[i] & (abs(da)<hfov/2) & (abs(v)<vfov/2)))
            self.checks += 1
            self.last_check = dict(owner=int(self.owners[i]),visible=count,pose=pos.tolist(),yaw=yaw,
                                   cell_center_offset_m=float(np.linalg.norm(self.pts[i]-pos)))
            if count>=4:
                self.reason = "confirmed_visible_region"
                return "stop"
            desired = math.atan2(rays[:,2].mean(), rays[:,0].mean())
            delta = wrap(desired-yaw)
            if abs(delta)>g.turn/2+1e-6:
                return "turn_right" if delta>0 else "turn_left"
            self.reject([i])
        if self.last_forward is not None and np.linalg.norm(pos-self.last_forward)<g.step*.25:
            self.stalls += 1
            self.route = None
        self.last_forward = None
        node = g.localize(pos)
        if self.route is None and not self.plan(pos,node):
            return "stop"
        window = self.route[self.route_i:self.route_i+32]
        self.route_i += int(np.argmin(np.linalg.norm(window-pos,axis=1)))
        j = self.route_i
        while j+1<len(self.route) and np.linalg.norm(self.route[j]-pos)<1.55*g.step:
            j += 1
        target = self.route[j]
        angle = math.atan2(target[2]-pos[2], target[0]-pos[0])
        key = cell,round(pos[1]/.1),round(yaw/g.turn)
        self.history[key] = self.history.get(key,0)+1
        if self.history[key]>5:
            self.reject([self.goal])
            if self.history[key]>12:
                self.reason = "no_progress"
                return "stop"
        options = []
        turns = round(2*math.pi/g.turn)
        for k in range(-(turns//2),turns-turns//2):
            th = yaw+k*g.turn
            end = pos + g.step*np.array([math.cos(th),0,math.sin(th)])
            endpoint = g.walk(pos,end,node)
            if endpoint is None:
                continue
            end[1] = g.xyz[endpoint,1]
            dest = g.cell(end),round(end[1]/.1), round(wrap(th)/g.turn)
            cost = np.linalg.norm(target-end)+.012*abs(k)+.045*max(0,self.history.get(dest,0)-1)
            options.append((cost,abs(wrap(th-angle)),k))
        if not options:
            self.reason = "no_valid_forward_motion"
            return "stop"
        k = min(options)[2]
        if k:
            return "turn_right" if k>0 else "turn_left"
        self.last_forward = pos.copy()
        return "move_forward"
