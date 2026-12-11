from mesh_semantic_nav.agent import public_tool_result


def test_private_planning_metadata_never_enters_tool_messages():
    raw={'found':True,'goal_reference':'internal_hash','waypoint_count':321,'planning_ms':10.}
    assert public_tool_result('plan',raw)=={'found':True}
    assert public_tool_result('reachable',{'reachable':True,'map_version':19})=={'reachable':True}
    assert public_tool_result('goal_region',{'status':'valid','semantic_cells':999})=={'status':'valid'}
    assert public_tool_result('plan',{'error':'RuntimeError','message':'/private/path'})=={'status':'tool_error'}
