"""HOV-SG skeleton adapter and native Detour share multi-height endpoint sets and execution."""
import gzip
import json
import math
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from common import E, ROOT, atomic, manifest, result, seed, sha, validate_run
from run_scene import Surface, finite, habitat, habitat_sim, inputs
from nav3d import Navigator
sys.path.append(str(E / "external-four-v1"))
from hov_policy import skeleton


def local_path(pf, a, b):
    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(a, "f4")
    path.requested_end = np.asarray(b, "f4")
    if not pf.find_path(path):
        return None
    # Short links may follow the support surface; reject routes around a wall or between stacked floors.
    direct = np.linalg.norm(a-b)
    if path.geodesic_distance > 1.25 * direct + .06:
        return None
    if not len(path.points) or np.linalg.norm(path.points[-1]-b) > .05 or np.linalg.norm(path.points[0]-a) > .05:
        return None
    return float(path.geodesic_distance), np.asarray(path.points)


class LayeredSkeleton:
    def __init__(self, surf):
        cache = ROOT / "skeletons" / surf.cache.parent.name / (surf.scene + ".npz")
        if cache.is_file():
            with np.load(cache) as f:
                self.nodes, edges, weights = (f[k] for k in ("nodes","edges","weights"))
        else:
            self.nodes, edges, weights = self.construct(surf)
            cache.parent.mkdir(exist_ok=True, parents=True)
            from io import BytesIO
            data = BytesIO()
            np.savez_compressed(data, nodes=self.nodes, edges=edges, weights=weights)
            atomic(cache, data.getvalue())
        self.tree = cKDTree(self.nodes)
        self.a = np.concatenate([edges[:,0], edges[:,1]])
        self.b = np.concatenate([edges[:,1], edges[:,0]])
        self.weights = np.tile(np.maximum(weights,1e-7),2)

    @staticmethod
    def construct(surf):
        surf.sample()
        pts = surf.points
        grid = np.floor((pts[:,[2,0]] - surf.origin[::-1])/surf.res).astype(int)
        strata = np.floor((pts[:,1]+.2)/.4).astype(int)
        nodes, edge_chunks, block_nodes = [], [], {}
        offset = 0
        for level in np.unique(strata):
            ids = np.flatnonzero(strata == level)
            rc = grid[ids]
            origin = rc.min(0)-2
            pix = rc-origin
            shape = tuple(pix.max(0)+3)
            mask = np.zeros(shape, np.uint8)
            mask[pix[:,0],pix[:,1]] = 1
            if len(ids)<5 or len(np.unique(pix[:,0]))<2 or len(np.unique(pix[:,1]))<2:
                continue
            v, e = skeleton(shape, np.packbits(mask).tobytes())
            if not len(e):
                continue
            dist, inds = cKDTree(pix).query(v)
            assert np.max(dist) < 1.e-6
            xyz = pts[ids[inds]].astype("f4")
            nodes.append(xyz)
            edge_chunks.append(e + offset)
            block_nodes[level] = (xyz,offset)
            offset += len(xyz)
        xyz = np.vstack(nodes) if nodes else np.empty((0,3),"f4")
        # A neighboring height band can connect only through a short, feasible surface segment.
        for level,(lower,first) in block_nodes.items():
            if level+1 not in block_nodes:
                continue
            upper,second = block_nodes[level+1]
            ds, js = cKDTree(upper).query(lower,k=[1,2,3,4],distance_upper_bound=.75)
            i,j = np.where(np.isfinite(ds))
            if len(i):
                edge_chunks.append(np.column_stack([first+i,second+js[i,j]]))
        edges = np.unique(np.sort(np.vstack(edge_chunks),axis=1),axis=0) if edge_chunks else np.empty((0,2),int)
        good, weights = [], []
        for a,b in edges:
            # Habitat's no-sliding short motion fast-path handles most skeleton arcs.
            if a==b:
                continue
            dest=surf.pf.try_step_no_sliding(xyz[a],xyz[b])
            back=surf.pf.try_step_no_sliding(xyz[b],xyz[a])
            if np.linalg.norm(dest-xyz[b])<=.015 and np.linalg.norm(back-xyz[a])<=.015:
                good.append((a,b)); weights.append(np.linalg.norm(xyz[a]-xyz[b]))
            else:
                link=local_path(surf.pf,xyz[a],xyz[b])
                if link is not None:
                    good.append((a,b)); weights.append(link[0])
        return xyz, np.asarray(good,int).reshape(-1,2), np.asarray(weights,float)


class HovNavigator(Navigator):
    def __init__(self, sim, surf, category, graph):
        super().__init__(sim,surf,category)
        self.graph = graph
        self.end_links = graph.tree.query(self.pts, k=[1,2,3,4], distance_upper_bound=1.5)
        self.skeleton_plans = 0

    def plan(self,pos):
        g=self.graph
        ids=np.flatnonzero(self.islands==self.pf.get_island(pos.astype("f4")))
        if self.rejected:
            ids=ids[~np.isin(ids, list(self.rejected))]
        if not len(ids):
            self.stop_reason="no_remaining_candidates"
            return False
        best=np.inf
        goal=None
        pieces=None
        via=False
        near=np.linalg.norm(self.pts[ids]-pos,axis=1)
        for ix in np.argsort(near,kind="stable"):
            if near[ix]>=min(best,1.5+1e-6): break
            j=ids[ix]
            link=local_path(self.pf,pos,self.pts[j])
            if link and link[0]<best:
                best,goal,pieces=link[0],j,[link[1]]
        start_nodes, start_cost, start_routes=[],[],{}
        for j in g.tree.query_ball_point(pos,1.5):
            link=local_path(self.pf,pos,g.nodes[j])
            if link:
                start_nodes.append(j); start_cost.append(link[0]); start_routes[j]=link[1]
        if start_nodes:
            src=len(g.nodes)
            a=np.r_[g.a,np.full(len(start_nodes),src)]
            b=np.r_[g.b,start_nodes]
            matrix=coo_matrix((np.r_[g.weights,np.maximum(start_cost,1e-7)],(a,b)),shape=(src+1,src+1)).tocsr()
            costs,parent=dijkstra(matrix,directed=True,indices=src,return_predecessors=True)
            gaps,ends=(v[ids] for v in self.end_links)
            ri,k=np.where(np.isfinite(gaps))
            js=ends[ri,k]
            lower=costs[js]+gaps[ri,k]
            for ix in np.argsort(lower,kind="stable"):
                if lower[ix]>=best-1.e-7:break
                node=int(js[ix]); target=int(ids[ri[ix]])
                tail=local_path(self.pf,g.nodes[node],self.pts[target])
                if not tail or costs[node]+tail[0]>=best:continue
                chain=[node]
                while parent[chain[-1]]!=src:
                    chain.append(int(parent[chain[-1]]))
                chain.reverse()
                parts=[start_routes[chain[0]]]
                for u,v in zip(chain,chain[1:]):
                    edge=local_path(self.pf,g.nodes[u],g.nodes[v])
                    if edge is None:break
                    parts.append(edge[1])
                else:
                    best=costs[node]+tail[0];goal=target;pieces=parts+[tail[1]];via=True
        if goal is None:
            self.stop_reason="skeleton_no_route"
            return False
        dense=[pos.copy()]
        for piece in pieces:
            for point in piece:
                a=dense[-1]
                length=np.linalg.norm(point-a)
                if length>1.e-6:
                    dense.extend(np.linspace(a,point,max(1,math.ceil(length/self.surface.res))+1)[1:])
        self.route=np.array(dense);self.route_i=0;self.goal=int(goal)
        self.skeleton_plans+=int(via)
        self.trace.append(dict(endpoint=self.pts[goal].tolist(),object_id=int(self.owners[goal]),
                               graph_cost_m=float(best),skeleton=via))
        return True


def run(dsname, scene, phase):
    ids=[i for i in manifest(dsname)[phase][scene] if not result("route",dsname,scene+"/"+i).exists()]
    if not ids:return
    ds,cfg,maps,cam,(rays,_,_f)=inputs(dsname,scene,ids)
    surf=None
    with habitat.Env(config=cfg,dataset=ds) as env:
        for ep in ds.episodes:
            key=scene+"/"+ep.episode_id
            rec=dict(key=key,category=ep.object_category,methods={})
            for method in ("detour","hov"):
                env.current_episode=ep;env.seed(seed(key));env.reset()
                start=env.sim.get_agent_state().position
                assert np.linalg.norm(start-ep.start_position)<.01
                initial=finite(env.get_metrics()["distance_to_goal"])
                if surf is None:
                    sim=cfg.habitat.simulator
                    surf=Surface(env.sim.pathfinder,maps,scene,rays,cam,sim.forward_step_size,np.deg2rad(sim.turn_angle),
                                 ROOT/"cache-route"/dsname)
                    graph=LayeredSkeleton(surf)
                actor=Navigator(env.sim,surf,ep.object_category) if method=="detour" else HovNavigator(env.sim,surf,ep.object_category,graph)
                inds=actor.islands==surf.pf.get_island(start.astype("f4"))
                digest=sha(np.ascontiguousarray(actor.pts[inds]).tobytes()+np.ascontiguousarray(actor.owners[inds]).tobytes())
                if method=="detour":
                    rec.update(candidate_digest=digest,count=int(inds.sum()),initial=initial,start=start.tolist())
                assert digest==rec["candidate_digest"] and initial==rec["initial"]
                actions=[];pos=[start.tolist()]
                while not env.episode_over:
                    action=actor.act().lower()
                    env.step(action)
                    actions.append({"stop":0,"move_forward":1,"turn_left":2,"turn_right":3}[action])
                    pos.append(env.sim.get_agent_state().position.tolist())
                m=env.get_metrics()
                r=dict(success=int(m["success"]),spl=finite(m["spl"]),final=finite(m["distance_to_goal"]),
                       length_m=float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()),positions=pos,
                       actions=actions,reason=actor.stop_reason,plans=actor.trace,
                       candidate_digest=digest,skeleton_plans=getattr(actor,"skeleton_plans",0))
                validate_run(r,initial)
                rec["methods"][method]=r
            atomic(result("route",dsname,key),gzip.compress(json.dumps(rec,allow_nan=False).encode(),compresslevel=2))
            print(key,{m:r["success"] for m,r in rec["methods"].items()},flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])

