"""Serial Jetbot verification with recorded RGB-D and independent scoring."""
import argparse
from dataclasses import asdict
import json
from math import pi
from pathlib import Path
import traceback
import numpy as np

from mesh_semantic_nav.fixtures import MeshBuilder, two_floor
from mesh_semantic_nav.types import Floor, GoalIntent
from mesh_semantic_nav.dynamics import DynamicEvent


def tag(number, x, y, z, floor='0', entity=None, size=.18):
    pose=[[0.,0.,-1.,x],[-1.,0.,0.,y],[0.,1.,0.,z],[0.,0.,0.,1.]]
    record={'id':number,'world_from_marker':pose,'floor':floor,'size':size}
    if entity:
        record['entity']=entity
    return record


def fixture(case, stitched_landing=False):
    if case=='elevator':
        bundle=two_floor(stitched_landing=stitched_landing)
        tags=[tag(1,-.3,-2.6,.28),tag(2,-.3,-2.95,.26),
              tag(3,1.25,2.90,1.08,'1',size=.23),tag(4,1.25,2.55,1.06,'1',size=.23),
              tag(5,3.5,2.6,1.07,'1',size=.26),tag(6,3.5,3.0,1.04,'1',size=.25),
              tag(7,5.9,2.52,1.08,'1',size=.23),tag(8,5.9,2.87,1.05,'1',size=.23),
              tag(9,6.95,2.25,1.08,'1',size=.24),tag(10,6.95,2.64,1.06,'1',size=.23),
              tag(11,8.88,1.22,1.08,'1',size=.24),tag(12,8.88,1.63,1.07,'1',size=.23)]
        return bundle,[-.90,2.8,pi,0.],GoalIntent('resolved',{'op':'near','anchors':['desk'],'floor':'1'},
                   '去二楼前台附近','fixture'),{'landmarks':tags},[],None
    builder=MeshBuilder()
    builder.box('floor',[0.,0.,-.05],[6.,4.,.1])
    builder.box('south',[0.,-2.,.35],[6.,.10,.70])
    builder.box('north',[0., 2.,.35],[6.,.10,.70])
    builder.box('west',[-3.,0.,.35],[.10,4.,.70])
    builder.box('east',[3.,0.,.35],[.10,4.,.70])
    chair=[1.4,0.,.22]
    dimensions=[.36,.32,.44]
    moving=case=='move'
    builder.box('chair',chair,dimensions,label='椅子',aliases=['椅子','chair'],properties=(
        {'movable':True,'physical_event_actor':True,'initial_center':chair[:2],
         'marker_to_center':[0.,-.03,-.183]} if moving else {}))
    checks=[]
    events=[]
    if moving:
        start=[-.9,0.,0.,0.]
        tags=[tag(1,.75,-.30,.28),tag(2,.80,.65,.26),tag(3,1.217,0.,.25,entity='chair')]
        checks.append({'id':'target-chair','floor':'0','xy':[-.70,0.],
                       'yaw':.12,'entity':'chair','alternative_xy':[1.55,.55]})
        events=[DynamicEvent(0.,id='chair',action='appear',position=chair,size=dimensions),
                DynamicEvent(.1,id='chair',action='move',position=[1.4,.42,.22],size=dimensions)]
        target=[1.4,.42]
    else:
        start=[-1.2 if case=='doors' else -2.,0.,0.,0.]
        tags=[tag(1,-.70 if case=='doors' else -.95,-.24,.28),
              tag(2,-.66 if case=='doors' else -.90,.24,.26),
              tag(4,-.10,1.73,.26),tag(5,-.11,1.30,.29)]
        target=chair[:2]
        # Wall has a direct gap and a second gap to its north.
        for name,y,length in [('lower',-1.25,1.5),('middle',.74,.48),('upper',1.90,.2)]:
            builder.box(name,[0.,y,.35],[.10,length,.70])
        checks=[{'id':'door-primary','floor':'0','xy':[-.65,0.],'yaw':0.,
                 'check_xy':[[-.04,y] for y in (-.20,0.,.20)]},
                {'id':'door-alternate','floor':'0','xy':[-.65,1.43],'yaw':0.,
                 'check_xy':[[-.04,y] for y in (1.20,1.38,1.56)]}]
        if case in {'doors','blocked'}:
            events.append(DynamicEvent(.7,id='primary',action='appear',position=[0.,0.,.35],size=[.12,1.,.70]))
        if case=='blocked':
            events.append(DynamicEvent(.7,id='alternate',action='appear',position=[0.,1.43,.35],size=[.12,.91,.70]))
    if case=='probe':
        checks=[]
    config={'landmarks':tags,'checks':checks,'policy':'decision'}
    if moving:
        config['visible_target']='chair'
    return builder.bundle([Floor('0',0.,['floor'])]),start,GoalIntent('resolved',
            {'op':'near','anchors':['chair'],'floor':'0'},'去椅子旁','fixture'),config,events,target


def save(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['probe','doors','move','blocked','elevator'],required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--stitch-landing',action='store_true')
    parser.add_argument('--camera',choices=['rtx','software'],default='software')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    from mesh_semantic_nav.runtime import launch_app
    bundle,start,intent,config,events,target=fixture(args.case,args.stitch_landing)
    config['camera']=args.camera
    save(out/'config.json',{'case':args.case,'start':start,'map_hash':bundle.fingerprint,
                           'verification':config,'intent':asdict(intent),'scoring_target':target,
                           'events':[asdict(event) for event in events]})
    launcher=launch_app(args.device,cameras=args.camera=='rtx')
    sim=None
    try:
        from mesh_semantic_nav.usd_export import export_usd
        from mesh_semantic_nav.verification_setup import export_markers, setup
        from mesh_semantic_nav.isaac_backend import JetbotAdapter
        from mesh_semantic_nav.geometry import build_grid
        from mesh_semantic_nav.regions import RegionCompiler
        from mesh_semantic_nav.navigation import Navigator
        from mesh_semantic_nav.route_execution import MultiFloorExecutor
        from mesh_semantic_nav.multifloor import record_capability
        bundle.save(out/'map')
        usd=export_usd(bundle,out/'scene.usdc')
        export_markers(usd,config['landmarks'])
        sim=JetbotAdapter(usd,launcher.app,oracle=False,initial_pose=start)
        sim.reset(start)
        if args.case=='elevator':
            link=next(c for c in bundle.connections if c.kind=='elevator')
            identity={
                'map_hash':bundle.fingerprint,'model_hash':sim.profile.model_hash,
                'controller_hash':sim.profile.controller_hash,
            }
            if args.calibration is None:
                from mesh_semantic_nav.calibration import calibrate
                try:
                    sim.oracle=True
                    record=dict(identity, **calibrate(sim,link,repetitions=1))
                finally:
                    sim.oracle=False
                save(out/'calibration.json',record)
            else:
                record=json.loads(args.calibration.read_text())
            if any(record[key]!=value for key,value in identity.items()):
                raise ValueError('Elevator calibration does not match this map and robot')
            link.verified=record_capability(sim.profile,link.kind,record['trials'],link.requirements)
            if not link.verified:
                raise ValueError('Elevator calibration did not pass')
            sim.install_elevator()
        if events:
            sim.configure_events(events)
        grids={f.id:build_grid(bundle,f.id,sim.profile,.05,track_movable=True) for f in bundle.floors}
        compilers={f:RegionCompiler(bundle,sim.profile,True) for f in grids}
        options=setup(sim,grids,sim.profile,config,start,'0',out)
        if args.case=='probe':
            provider=options['pose_provider']; detections=[]
            for _ in range(12):
                obs=sim.step(0.,0.)
                fix=provider.update(obs,expected_floor='0')
                detections.append({'time':obs.timestamp,'markers':list(provider.observer.detect(obs.rgbd)),
                                   'pose':fix.xy_yaw.tolist(),'status':fix.status})
            result={'status':'verified' if any(x['status']=='verified' for x in detections) else 'no_verified_pose',
                    'detections':detections}
        elif args.case=='elevator':
            result=MultiFloorExecutor(sim,bundle,sim.profile,grids,compilers,**options).run(intent,start,'0','1',180.)
        else:
            result=Navigator(sim,grids['0'],sim.profile,compilers['0'],'semantic_scan_match',
                             **options).run(intent,start,100.,max_stall=15.,reset=False)
        if sim.truth_trajectory and target is not None:
            from shapely import Point, box
            x,y=target
            xy=sim.truth_trajectory[-1]['xyz'][:2]
            distance=box(x-.18,y-.16,x+.18,y+.16).distance(Point(*xy))
            result['truth_legal_terminal']=bool(result.get('arrived') and 0.<distance<=.75)
        if args.case=='elevator' and sim.truth_trajectory:
            xyz=sim.truth_trajectory[-1]['xyz']
            from shapely import Point, box
            distance=box(7.5,-.3,8.5,.3).distance(Point(*xyz[:2]))
            result['truth_legal_terminal']=bool(result.get('arrived') and 0.<distance<=.75 and
                  abs(xyz[2]-.8-sim.profile_evidence['nominal_base_ground_offset'])<.15)
        metrics=sim.truth_metrics()
        save(out/'result.json',result)
        save(out/'physics_metrics.json',metrics)
        save(out/'trajectory.json',sim.truth_trajectory)
        save(out/'event_log.json',sim.event_log)
        print(json.dumps({k:v for k,v in result.items() if k in
                         {'arrived','status','truth_legal_terminal','revalidation','detections','map_revisions'}}),flush=True)
    except Exception as exc:
        save(out/'failure.json',{'error':str(exc),'traceback':traceback.format_exc()})
        raise
    finally:
        if sim is not None:
            sim.close()
        launcher.app.close()


if __name__=='__main__':
    main()
