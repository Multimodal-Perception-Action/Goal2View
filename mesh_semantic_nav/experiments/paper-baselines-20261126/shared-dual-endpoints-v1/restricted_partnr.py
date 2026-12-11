"""PARTNR Furniture target policy restricted to the supplied finite candidate set."""
import math
from types import SimpleNamespace as NS

import habitat_sim
import magnum as mn
import numpy as np
from authors import StaticFurniture, StaticObject, StaticWorld, source_functions

SCOPE = dict(np=np, mn=mn, habitat_sim=habitat_sim,
             get_angle_to_pos=lambda v: math.atan2(-v[2], v[0]),
             get_obj_from_handle=lambda sim, handle: sim.obj,
             get_global_keypoints_from_object_id=lambda sim, oid: [sim.obj.center],
             Object=StaticObject, Receptacle=type('Receptacle',(),{}),
             Floor=type('Floor',(),{}), Room=type('Room',(),{}), Furniture=StaticFurniture)
occluded, = source_functions('navmesh_utils.py', ['snap_point_is_occluded'], SCOPE)


def snap(target_position, height, sim, target_object_ids, ignore_object_ids, **kwargs):
    sim.tries += 1
    dist = np.linalg.norm(sim.candidates - np.asarray(target_position), axis=1)
    for idx in np.argsort(dist, kind='stable'):
        if dist[idx] > 1.800001:
            break
        point = mn.Vector3(sim.candidates[idx])
        if not occluded(target_position, point, height, sim, target_object_ids=target_object_ids,
                        ignore_object_ids=ignore_object_ids):
            angle = SCOPE['get_angle_to_pos'](np.asarray(target_position - point))
            sim.selected = int(idx)
            return point, angle, True
    return None, None, False


SCOPE['embodied_unoccluded_navmesh_snap'] = snap
set_target, = source_functions('oracle_nav_skill.py', ['set_target'], SCOPE)


def choose(pf, start, rays, points, oid, lo, hi, episode_seed):
    obj = StaticFurniture(oid,lo,hi)
    world = StaticWorld(pf,start,rays,obj)
    world.tries, world.candidates, world.selected = 0, points, None
    graph = NS(get_node_from_name=lambda name: obj)
    env = NS(world_graph={0:graph},sim=world)
    ctx = NS(env=env, agent_uid=0, target_is_set=False, articulated_agent=None,
             failed=False, get_agent_object_ids=lambda: ([],[]))
    state = np.random.get_state()
    try:
        np.random.seed(episode_seed)
        set_target(ctx,str(oid),env)
    finally:
        np.random.set_state(state)
    idx = None if world.dynamic_target is None else world.selected
    if idx is not None:
        assert np.array_equal(np.asarray(world.dynamic_target), points[idx])
    return idx, dict(attempts=world.tries, hits=world.counts)
