import numpy as np
from scipy.ndimage import label
from policy import approaches

def inspect_first_action(policy):
    pos, _ = policy.pose()
    action = policy.act()
    grid = policy.free
    rc = policy.rc(pos[[0,2]])
    start = None
    if policy.is_cell(rc):
        if grid[rc]:
            start = rc
        else:
            low = np.maximum(np.asarray(rc)-2, 0)
            near = np.argwhere(grid[low[0]:rc[0]+3, low[1]:rc[1]+3]) + low
            for ij in sorted(near, key=lambda x: np.linalg.norm(policy.cells(x)-pos[[0,2]])):
                x,z = policy.cells(ij)
                actual = policy.try_step(pos, np.array([x,pos[1],z]))
                if np.linalg.norm(actual[[0,2]] - [x,z]) < .035:
                    start = tuple(ij)
                    break
    # Four-neighbour components coincide with eight-neighbour connectivity
    # when diagonal moves require both side cells free, as in the original solver.
    components, _ = label(grid)
    reachable = np.zeros_like(grid) if start is None else components == components[start]
    height_count = sum(item["max_y"] >= pos[1]-.3 and item["min_y"] <= pos[1]+2.1 for item,_ in policy.entities)
    allowed = policy.raw & approaches(grid,policy.res,policy.step,policy.turn)
    masks = (policy.raw, allowed, policy.good, policy.good & ~policy.rejected)
    counts = [int(mask.sum()) for mask in masks]
    connected = [int((mask & reachable).sum()) for mask in masks]
    if not height_count: cause = "all_instances_outside_height"
    elif start is None: cause = "start_not_attached"
    elif not counts[0]: cause = "no_standable_near_object"
    elif not connected[0]: cause = "near_cells_disconnected_in_slice"
    elif not connected[1]: cause = "no_connected_last_step"
    elif not connected[2]: cause = "no_connected_visible_cell"
    elif not connected[3]: cause = "continuous_stop_veto"
    else: cause = "replay_differs_or_search_failure"
    return dict(cause=cause,first_action=action,stop=policy.stop_reason,instances=len(policy.entities),
                eligible_instances=int(height_count),totals=counts,connected=connected,start_attached=start is not None)
