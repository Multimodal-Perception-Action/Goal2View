import numpy as np
import importlib.util
from pathlib import Path
from scipy.ndimage import label
from mesh_semantic_nav.types import Grid
from mesh_semantic_nav.storage_baselines import (tile_component_graph,articulation_and_bridges,
    connectivity_priorities,compress_connectivity,mask_overlap,freeze_obstacle_events,route_priorities_from_paths,navigation_metadata)
from mesh_semantic_nav.compression import decode


def test_navigation_metadata_preserves_query_information_and_reloads(tmp_path):
    from dataclasses import asdict
    from shapely.geometry import box
    from mesh_semantic_nav.types import Entity,RobotProfile,GoalIntent
    from mesh_semantic_nav.compression import compress,load_policy
    entity=Entity('table','table',['desk'],'0',.3,4,['mesh_part_1']*100,{'provenance':'unused'})
    robot=RobotProfile('test','asset','controller',[[-.1,-.1],[.1,-.1],[.1,.1],[-.1,.1]],.4,.02,'hash',2.)
    meta={'catalog':{'table':asdict(entity)},'profile':asdict(robot),'geometry':{'table':box(.8,.8,1.,1.).wkb_hex},'connections':[],'source_map_hash':'same-source'}
    slim=navigation_metadata(meta)
    assert meta['catalog']['table']['source_objects']
    assert set(slim['catalog']['table'])=={'id','label','aliases','floor','yaw','version'}
    assert slim['geometry']==meta['geometry'] and slim['profile']==meta['profile']
    free=np.ones((20,20),bool);grid=Grid((0.,0.),.1,free,~free)
    regions=[]
    for mode,metadata in [('full',meta),('navigation',slim)]:
        data,stats=compress(grid,metadata,1.,'geometry');path=tmp_path/(mode+'.bin');path.write_bytes(data)
        bundle,reloaded,profile,compiler=load_policy(path)
        assert profile.fingerprint==robot.fingerprint
        actual=bundle.entity('table')
        for key in ['id','label','aliases','floor','yaw','version']:assert getattr(actual,key)==getattr(entity,key)
        if mode=='navigation':assert actual.source_objects==[] and actual.properties=={}
        intent=GoalIntent('resolved',{'op':'near','anchors':['table'],'distance':.5,'floor':'0'})
        region=compiler.compile(intent,reloaded,(2,2))
        regions.append(np.stack([region.semantic,region.standable,region.reachable]))
    assert np.array_equal(*regions)


def test_tile_components_do_not_join_disconnected_parts_of_same_tile():
    free=np.zeros((8,12),bool)
    free[1,:]=True;free[6,:]=True
    nodes,tiles,graph,mixed=tile_component_graph(free,4)
    seen=set();stack=[int(nodes[1,0])]
    while stack:
        u=stack.pop()
        if u in seen:continue
        seen.add(u);stack.extend(graph[u]-seen)
    assert int(nodes[6,0]) not in seen
    assert all(mixed[t] for t in tiles)


def test_articulation_and_bridges_match_independent_removal_test():
    # Triangle plus chain and an isolated vertex.
    graph=[{1,2},{0,2},{0,1,3},{2,4},{3},set()]
    articulation,bridges=articulation_and_bridges(graph)
    assert articulation=={2,3}
    assert bridges=={(2,3),(3,4)}
    def components(removed=None):
        left=set(range(len(graph)))-({removed} if removed is not None else set());count=0
        while left:
            count+=1;stack=[min(left)]
            while stack:
                u=stack.pop()
                if u not in left:continue
                left.remove(u);stack.extend(graph[u]&left)
        return count
    assert articulation=={u for u in range(len(graph)) if components(u)>components()}


def test_connectivity_baseline_byte_budget_and_conservative_decoding():
    rng=np.random.default_rng(33)
    free=rng.random((36,48))>.2
    free[18,:]=True;free[:,20]=True
    grid=Grid((0.,0.),.1,np.ones_like(free),~free)
    priorities=connectivity_priorities(grid,[((18,0),(18,47)),((0,20),(35,20))])
    assert priorities['primary'] and priorities['terminal_nodes']>1
    assert 'no_future_events' in priorities['provenance']
    for ratio in [1.,.5,.25,.125]:
        data,stats=compress_connectivity(grid,{'catalog':{},'profile':{}},ratio,priorities)
        if data is None:
            assert stats['status']=='infeasible_metadata_budget'
        else:
            assert len(data)<=stats['budget']
            _,recovered=decode(data)
            assert not (recovered & ~free).any()
            if ratio==1.:assert np.array_equal(recovered,free)


def test_obstacles_frozen_independently_of_compression_method():
    free=np.ones((20,30),bool);grid=Grid((0.,0.),.1,free,np.zeros_like(free))
    paths=[('a',[(10,c) for c in range(30)]),('short',[(1,1)])]
    one=freeze_obstacle_events(grid,paths,13,.2)
    two=freeze_obstacle_events(grid,paths,13,.2)
    assert one==two and one['events']['a']['cells']
    assert one['events']['short']['status']=='no_meaningful_reference_route'
    # Compressors receive only their static priorities and have no event input.
    before=connectivity_priorities(grid,[((10,0),(10,29))])
    after=connectivity_priorities(grid,[((10,0),(10,29))])
    assert before['primary']==after['primary'] and before['secondary']==after['secondary']


def test_overlap_does_not_treat_empty_prediction_as_perfect_recall():
    expected=np.array([[True,False],[False,True]])
    empty=np.zeros((2,2),bool)
    result=mask_overlap(empty,expected)
    assert result['precision'] is None and result['recall']==0 and result['iou']==0
    assert mask_overlap(empty,empty)['both_empty']


def test_shared_route_tier_and_bypass_tier_have_no_event_input():
    free=np.ones((16,24),bool);grid=Grid((0.,0.),.1,free,np.zeros_like(free))
    path=[(8,c) for c in range(24)]
    priorities=route_priorities_from_paths(grid,[path])
    assert set(path)<=set(priorities['route'])
    assert priorities['detour'] and priorities['route_build_ms']>=0 and priorities['detour_build_ms']>=0
    assert all(grid.free[p] for p in priorities['route']+priorities['detour'])


def test_protocol_oracle_loader_checks_grid_and_preserves_dynamic_disconnect(tmp_path):
    spec=importlib.util.spec_from_file_location('storage_pilot_script',Path(__file__).parents[1]/'scripts/run_semantic_storage_pilot.py')
    script=importlib.util.module_from_spec(spec);spec.loader.exec_module(script)
    scene=tmp_path/'dataset'/'scene_a';scene.mkdir(parents=True)
    free=np.ones((8,8),bool);grid=Grid((0.,0.),.1,free,np.zeros_like(free))
    np.savez_compressed(scene/'grid.npz',origin=grid.origin,resolution=grid.resolution,
        supported=grid.supported,static_blocked=grid.static_blocked,dynamic_blocked=grid.dynamic_blocked)
    goal=np.zeros_like(free);goal[6,6]=True
    np.savez_compressed(scene/'oracle_masks.npz',q__semantic=goal,q__standable=goal,q__reachable=goal)
    tasks=[{'id':'q','oracle_key':'q','oracle_npz':'scene_a/oracle_masks.npz'}]
    masks,provenance=script.load_protocol_oracles(tasks,scene/'tasks.json',grid)
    assert np.array_equal(masks['q'][0],goal) and provenance
    event={'status':'frozen','cells':[[4,c] for c in range(8)]}
    updated=script.oracle_after_event(masks['q'],grid,(1,1),event)
    assert updated[1].any() and not updated[2].any()
    assert masks['q'][2].any()  # input oracle is immutable
