"""Bake a multi-height cell graph and per-instance visibility evidence before deployment."""
import json
import sys
import time
import hashlib
from shutil import copyfile
import numpy as np
from world import ROOT, setup, rays, habitat
from surface import Surface

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
VOCAB = {
    "hssd": "bed chair couch potted_plant toilet tv".split(),
    "mp3d": "chair table picture cabinet cushion sofa bed chest_of_drawers plant sink toilet stool towel tv_monitor shower bathtub counter fireplace gym_equipment seating clothes".split()
}


def adjacent_graph(surface):
    surface.sample()
    pts = surface.points.astype("f4")
    cells = np.floor((pts[:, [0, 2]]-surface.origin)/surface.res).astype(np.int64)
    width = np.ptp(cells[:, 1])+5
    alt = np.rint(pts[:, 1]*1000).astype(np.int64)
    span = np.ptp(alt)+2000
    def pack(x, z, y):
        return (x*width+z)*span+y
    keys = pack(cells[:, 0], cells[:, 1], alt)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    start = time.monotonic()
    edges = []
    for dx, dz in DIRECTIONS:
        want = pack(cells[:, 0]+dx, cells[:, 1]+dz, alt)
        place = np.searchsorted(sorted_keys, want).clip(0, len(keys)-1)
        before = (place-1).clip(0, len(keys)-1)
        nearest = order[np.where(abs(sorted_keys[before]-want)<abs(sorted_keys[place]-want), before, place)]
        candidates = np.flatnonzero((cells[nearest, 0]==cells[:, 0]+dx)&
                                    (cells[nearest, 1]==cells[:, 1]+dz)&(abs(alt[nearest]-alt)<=100))
        good = []
        step = surface.pf.try_step_no_sliding
        for i in candidates:
            j = nearest[i]
            a, b = pts[i], pts[j]
            ab = step(a, b)-b
            if ab.dot(ab) > .012**2:
                continue
            ba = step(b, a)-a
            if ba.dot(ba) <= .012**2:
                good.append((i, j))
        edges.append(np.asarray(good, dtype="i4").reshape(-1, 2))
        print("connectivity", dx, dz, len(good), "seconds", round(time.monotonic()-start), flush=True)
    return pts, np.concatenate(edges)


def bake_view(points, owners, geom, camera):
    ids = np.unique(owners)
    samples = np.asarray([geom.samples[int(i)] for i in ids], dtype="f4").reshape(-1, 48, 3)
    packed = np.empty((len(points), 6), dtype="u1")
    for k, oid in enumerate(ids):
        group = np.flatnonzero(owners == oid)
        for offset in range(0, len(group), 256):
            idx = group[offset:offset+256]
            eyes = points[idx].copy()
            eyes[:, 1] += camera[0]
            dr = np.ascontiguousarray(samples[k][None]-eyes[:, None])
            origins = np.ascontiguousarray(np.broadcast_to(eyes[:, None], dr.shape))
            directions = dr.reshape(-1, 3)
            hits = geom.scene.run(origins.reshape(-1, 3), directions, output=1)
            face = hits["primID"]
            mask = ((face >= 0) & (geom.owners[np.maximum(face, 0)] == oid) &
                    (abs(hits["tfar"]-1)*np.linalg.norm(directions, axis=1) < .075))
            mask = mask.reshape(-1, 48)
            packed[idx] = np.packbits(mask, axis=1)
            if offset == 0:
                # Independent check against the live implementation, at a fixed heading.
                heading = .73
                check, _ = geom.measure(eyes[:1], int(oid), heading, camera[1], camera[2])
                ray = dr[0]
                da = (np.arctan2(ray[:, 2], ray[:, 0])-heading+np.pi)%(2*np.pi)-np.pi
                dep = np.linalg.norm(ray[:, [0, 2]], axis=1)*np.cos(da)
                inside = (abs(da)<camera[1]/2)&(abs(np.arctan2(ray[:, 1], np.maximum(dep, 1e-6)))<camera[2]/2)
                assert round(check[0]*48) == np.count_nonzero(mask[0] & inside)
    return ids, samples, packed


def main(dataset, scene):
    folder = ROOT/"maps"/dataset/scene
    folder.mkdir(parents=True, exist_ok=True)
    ds, cfg, maps, source, camera, archive = setup(dataset, scene)
    geom = rays(dataset, scene, source, maps)
    h = cfg.habitat.simulator
    with habitat.Env(config=cfg, dataset=ds) as env:
        env.reset()
        # Existing maps are read only. Any uncached candidate construction stays here.
        work = ROOT/"offline-cache"/dataset
        surface = Surface(env.sim.pathfinder, maps, scene, geom, camera, h.forward_step_size,
                          np.deg2rad(h.turn_angle), work)
        graph = folder/"travel.npz"
        if not graph.exists():
            pts, edges = adjacent_graph(surface)
            tmp = folder/"travel.tmp.npz"
            np.savez_compressed(tmp, pts=pts, edges=edges, origin=surface.origin,
                                res=surface.res, step=surface.step, turn=surface.turn, camera=camera)
            tmp.replace(graph)
        entities = json.loads((maps/(scene+".json")).read_bytes())["entities"]
        for category in VOCAB[dataset]:
            dest = folder/(category+".npz")
            if dest.exists():
                continue
            prior = archive/"cache"/scene/(category+".npz")
            if prior.exists():
                with np.load(prior) as z:
                    points, owners = z["pts"], z["owners"]
            elif any(e["category"] == category for e in entities):
                points, owners = surface.goals(category)[:2]
            else:
                points, owners = np.empty((0,3), "f4"), np.empty(0, "i4")
            ids, samples, mask = bake_view(points, owners, geom, camera)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, pts=points, owners=owners, ids=ids, samples=samples, mask=mask)
            tmp.replace(dest)
            print("semantic", category, len(points), flush=True)
        inventory = {p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                     for p in sorted(folder.glob("*.npz"))}
        (folder/"inventory.json").write_text(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
