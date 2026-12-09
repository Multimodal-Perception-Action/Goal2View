"""Independently audit by the typical annotated room floor height; level boxes can span multiple stories."""
import json,sys,shutil
import concurrent.futures
import numpy as np
import habitat_sim as hs
from layout import *
from survey import independent,voxels
def audit(s):
    root=WORK/'frames'/s;r=json.loads((root/'coverage.json').read_bytes())
    if r.get('height_source')=='region floor medians':return
    mesh=Path(F['meshes'][s]);lines=[line.split() for line in mesh.with_suffix('.house').read_text().splitlines()]
    ls={int(t[1]):float(t[6]) for t in lines if t and t[0]=='L'}
    rooms={k:[float(t[8]) for t in lines if t and t[0]=='R' and int(t[2])==k and t[5]!='s'] for k in ls}
    levels=np.asarray([np.median(rooms[k]) if rooms[k] else ls[k] for k in sorted(ls)])
    cfg=hs.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=1;cfg.enable_physics=False
    ag=hs.agent.AgentConfiguration();sensors=[]
    for key,typ in [('rgb',hs.SensorType.COLOR),('depth',hs.SensorType.DEPTH)]:
        sensor=hs.CameraSensorSpec();sensor.uuid=key;sensor.sensor_type=typ;sensor.position=[0,1.1,0];sensor.hfov=90;sensor.resolution=[120,160];sensors.append(sensor)
    ag.sensor_specifications=sensors
    all_cells=set();old_cells=set()
    for i,f in enumerate(frames(s)):
        vs=voxels(f);all_cells.update(vs)
        if i<16:old_cells.update(vs)
    with hs.Simulator(hs.Configuration(cfg,[ag])) as sim:
        pf=sim.pathfinder;assert pf.load_nav_mesh(str(mesh.with_suffix('.navmesh')))
        a=independent(sim,sim.get_agent(0),pf,old_cells,73129,levels)
        b=independent(sim,sim.get_agent(0),pf,all_cells,73129,levels)
    assert a['tested']==b['tested'] and all(b['by_level'][k]['hits']>=val['hits'] for k,val in a['by_level'].items())
    r.update(height_source='region floor medians',level_z=levels.tolist(),sparse_surface=a,dense_surface=b)
    original=root/'coverage-initial.json'
    if not original.exists():shutil.copyfile(root/'coverage.json',original)
    tmp=root/'floor-audit.tmp';tmp.write_text(json.dumps(r));tmp.replace(root/'coverage.json')
    print(s,list(levels),len(b['by_level']),b['recall'],flush=True)
if __name__=='__main__':
    # One Habitat renderer per process.
    with concurrent.futures.ProcessPoolExecutor(3) as pool:list(pool.map(audit,SCENES))

