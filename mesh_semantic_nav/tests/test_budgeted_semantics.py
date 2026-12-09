import numpy as np
from shapely.geometry import Point
from mesh_semantic_nav.types import Grid
from mesh_semantic_nav.compression import compress,decode


def test_semantic_geometry_is_budgeted_and_approximation_declared():
    grid=Grid((0.,0.),.05,np.ones((16,16),bool),np.zeros((16,16),bool),'0')
    metadata={'geometry':{'round_object':Point(1,1).buffer(.5,resolution=512).wkb_hex}}
    data,stats=compress(grid,metadata,.5,'route',[(2,2),(3,3)],[])
    assert data is not None and len(data)<=stats['budget']
    meta,free=decode(data)
    assert 'geometry_quality' in meta and 'round_object' in meta['geometry']
    assert not np.any(free & ~grid.free)


def test_capability_profile_does_not_embed_contact_log():
    from mesh_semantic_nav.fixtures import fixture_profile
    from mesh_semantic_nav.multifloor import record_capability
    import json
    profile=fixture_profile();trial={'arrived':True,'physical_steps':1,'physics_metrics':{'contacts':['x']*10000}}
    assert record_capability(profile,'elevator',[trial],{'rise_m':.8})
    assert len(json.dumps(profile.capabilities))<600
