from mesh_semantic_nav.isaac_backend import contact_kind


def test_terrain_contact_is_not_a_body_collision():
    assert contact_kind('/Robot/left_wheel/Collision',True)=='terrain_support'
    assert contact_kind('/Robot/left_wheel/Collision',False)=='wheel_foot_obstacle'
    assert contact_kind('/Robot/chassis/geometry/body',True)=='body_collision'
    assert contact_kind('/Robot/FL_foot/collisions',True)=='terrain_support'
def test_physx_object_and_dict_hits_are_equivalent():
    from types import SimpleNamespace
    from mesh_semantic_nav.isaac_backend import external_hit_distance
    import pytest
    record={'rigidBody':'/World/platform','collision':'/World/platform/mesh','distance':.4}
    native=SimpleNamespace(rigid_body='/World/platform',collision='/World/platform/mesh',distance=.4)
    assert external_hit_distance(record,'/World/Robot')==external_hit_distance(native,'/World/Robot')==.4
    native.rigid_body='/World/Robot/body'
    assert external_hit_distance(native,'/World/Robot') is None
    with pytest.raises(ValueError):external_hit_distance({'distance':1.},'/World/Robot')

