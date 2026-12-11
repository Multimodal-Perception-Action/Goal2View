import numpy as np, habitat_sim as hs, sys
from geometry import D,F
from pathlib import Path
from itertools import permutations, product
for s in F['pilot']:
    mesh=Path(F['meshes'][s]);cfg=hs.SimulatorConfiguration();cfg.scene_id=str(mesh);cfg.gpu_device_id=1
    cam=hs.CameraSensorSpec();cam.uuid='instance';cam.sensor_type=hs.SensorType.SEMANTIC;cam.resolution=[8,8]
    ag=hs.agent.AgentConfiguration();ag.sensor_specifications=[cam]
    house={};classes={}
    for line in mesh.with_suffix('.house').read_text().splitlines():
        t=line.split()
        if t and t[0]=='O':house[int(t[1])]=np.array(t[4:7],float)
        if t and t[0]=='C':classes[int(t[1])]=t[3]
    with hs.Simulator(hs.Configuration(cfg,[ag])) as sim:
        pairs=[]
        for k,obj in enumerate(sim.semantic_scene.objects):
            if obj is None:continue
            if len(pairs)<4:print(s,k,obj.id,obj.category.name(),obj.aabb.center,house.get(k),flush=True)
            if k in house:pairs.append((house[k],np.asarray(obj.aabb.center)))
        if not pairs:continue
        a,b=np.array(pairs).transpose(1,0,2);results=[]
        for axes in permutations([0,1,2]):
            for sign in product([-1,1],repeat=3):
                mapped=a[:,axes]*sign; delta=np.median(b-mapped,0)
                med=np.median(np.linalg.norm(mapped+delta-b,axis=1));results.append((float(med),axes,sign,delta.tolist()))
        print('fit',s,sorted(results)[:2],flush=True)

