"""Command-line entry points; each run uses a new evidence directory."""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import sys
import time
import hashlib
import numpy as np
from .bundle import MapBundle, from_audit
from .types import RobotProfile,GoalIntent


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def profile(path): return RobotProfile(**read(path))


def save(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def source_fingerprint():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def launch_physics(args):
    from .runtime import launch_app
    verification=getattr(args,'verification_config',None)
    launcher=launch_app(args.device,cameras=args.video or bool(verification and read(verification).get('camera')!='software'))
    from .isaac_backend import JetbotAdapter,Go2Adapter
    sim=(JetbotAdapter(args.usd,launcher.app,oracle=args.localization=='oracle',initial_pose=args.start) if args.robot=='jetbot'
         else Go2Adapter(args.usd,args.checkpoint,launcher.app,oracle=args.localization=='oracle',device=launcher.effective_device,initial_pose=args.start))
    return launcher,sim


def initialize_robot(sim,args):
    observation=sim.reset(args.start)
    if args.control_profile:
        from .isaac_backend import apply_control_profile
        apply_control_profile(sim,args.control_profile)
    if args.video:
        video=Path(args.output+'.mp4');video.parent.mkdir(parents=True,exist_ok=True)
        if video.exists():raise FileExistsError(video)
        sim.enable_video(video)
    return observation


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {'parse','agent','annotate','replay','import-mp3d','compress-building'}:
        from .commands import extended_main
        return extended_main(argv)
    parser=argparse.ArgumentParser(prog='meshnav'); sub=parser.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build'); b.add_argument('--audit',required=True); b.add_argument('--annotations',required=True); b.add_argument('--output',required=True)
    f=sub.add_parser('fixture'); f.add_argument('--kind',choices=['room','two_floor'],required=True); f.add_argument('--output',required=True)
    u=sub.add_parser('export-usd'); u.add_argument('--bundle',required=True); u.add_argument('--output',required=True)
    for name in ['query','preview','compress']:
        q=sub.add_parser(name); q.add_argument('--bundle',required=True); q.add_argument('--profile',required=True)
        q.add_argument('--floor',default='0'); q.add_argument('--resolution',type=float,default=.05)
        q.add_argument('--output',required=True); q.add_argument('--intent'); q.add_argument('--start',type=float,nargs=2,default=[0,0])
        q.add_argument('--mode',choices=['bbox','mesh','index'],default='mesh')
        if name=='compress':
            q.add_argument('--ratio',type=float,required=True); q.add_argument('--strategy',choices=['geometry','route','route_detour'],required=True)
            q.add_argument('--priority-file')
    for name in ['navigate','navigate-building','calibrate']:
        n=sub.add_parser(name); n.add_argument('--usd',required=True); n.add_argument('--robot',choices=['jetbot','go2'],required=True)
        n.add_argument('--checkpoint'); n.add_argument('--device',default='cuda:0'); n.add_argument('--output',required=True)
        n.add_argument('--video',action='store_true')
        n.add_argument('--control-profile')
        n.add_argument('--start',type=float,nargs=4,required=True,metavar=('X','Y','YAW','FLOOR_Z'))
        n.add_argument('--localization',choices=['oracle','odometry','scan_match','semantic_scan_match'],default='oracle'); n.add_argument('--seconds',type=float,default=60)
        if name in {'navigate','navigate-building'}:
            maps=n.add_mutually_exclusive_group(required=True)
            maps.add_argument('--bundle'); maps.add_argument('--policy-map')
            goal=n.add_mutually_exclusive_group(required=True)
            goal.add_argument('--intent'); goal.add_argument('--goal',type=float,nargs=2)
            n.add_argument('--floor',default='0'); n.add_argument('--events')
            n.add_argument('--annotation',help='Independent scorer-only ground truth; never passed to policy')
            n.add_argument('--verification-config',help='Local landmark catalog and dual-map review settings')
            n.add_argument('--mode',choices=['bbox','mesh','index'],default='mesh'); n.add_argument('--resolution',type=float,default=.05)
        if name=='navigate-building':
            n.add_argument('--goal-floor',required=True); n.add_argument('--capability-record',action='append',default=[])
        if name=='calibrate':
            n.add_argument('--bundle'); n.add_argument('--connection'); n.add_argument('--repetitions',type=int,default=2)
    a=parser.parse_args(argv)
    if a.command in {'navigate','navigate-building'}:
        if bool(a.verification_config)!=(a.localization=='semantic_scan_match'):
            parser.error('Semantic RGB-D localization requires --verification-config and vice versa')
        if a.verification_config and (not a.bundle or a.robot!='jetbot' or not a.intent):
            parser.error('RGB-D verification requires the full map bundle, Jetbot and a semantic intent')
    if a.command=='build':
        b=from_audit(a.audit,read(a.annotations)); b.save(a.output)
        loaded=MapBundle.load(a.output); print(json.dumps({'hash':loaded.fingerprint,'entities':len(b.entities),'triangles':len(b.triangles)})); return
    if a.command=='fixture':
        from . import fixtures
        b=getattr(fixtures,a.kind)(); b.save(a.output); return
    if a.command=='export-usd':
        from .usd_runtime import ensure_offline_usd
        ensure_offline_usd()
        from .usd_export import export_usd
        export_usd(MapBundle.load(a.bundle),a.output)
        return
    if a.command in {'query','preview','compress'}:
        from .geometry import build_grid
        from .regions import RegionCompiler
        b=MapBundle.load(a.bundle); p=profile(a.profile); grid=build_grid(b,a.floor,p,a.resolution)
        region=None
        if a.intent:
            from .language import intent_from_record
            intent=intent_from_record(read(a.intent),b)
            region=RegionCompiler(b,p,a.mode=='index','bbox' if a.mode=='bbox' else 'mesh').compile(intent,grid,grid.cell(a.start))
        if a.command=='query':
            if region is None: parser.error('query requires --intent')
            from .planning import RegionPlanner
            result=RegionPlanner().plan(grid,region,grid.cell(a.start))
            save(a.output,dict(status=region.status,semantic_cells=int(region.semantic.sum()),standable_cells=int(region.standable.sum()),
                 reachable_cells=int(region.reachable.sum()),route=asdict(result))); return
        if a.command=='preview':
            import matplotlib; matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(10,9)); image=np.where(grid.free,1.,0.)
            ax.imshow(image,origin='lower',cmap='gray',extent=[grid.origin[0],grid.origin[0]+image.shape[1]*grid.resolution,grid.origin[1],grid.origin[1]+image.shape[0]*grid.resolution])
            if region is not None:
                y,x=np.where(region.semantic); ax.scatter(grid.origin[0]+(x+.5)*grid.resolution,grid.origin[1]+(y+.5)*grid.resolution,s=2,c='orange',alpha=.4)
            for e in b.entities:
                if e.id not in {'tea_table','guest_chair_1','guest_chair_2','guest_chair_3','host_chair','display_cabinet','door_leaf'}: continue
                tri=b.triangles_for(e.id); mid=(tri.reshape(-1,3).min(0)+tri.reshape(-1,3).max(0))/2
                ax.text(mid[0],mid[1],e.id,fontsize=7)
            ax.set_aspect('equal'); ax.set_xlabel('World X (m)'); ax.set_ylabel('World Y (m)')
            fig.savefig(a.output,dpi=160); plt.close(fig); return
        from .compression import compress
        priority=read(a.priority_file) if a.priority_file else {}
        from .geometry import GeometryStore
        geometry=GeometryStore(b)
        meta={'source_map_hash':b.fingerprint,'catalog':b.catalog,'profile':asdict(p),'geometry':{e.id:geometry.footprint(e.id).wkb_hex for e in b.entities},
              'connections':[asdict(x) for x in b.connections]}
        started=time.perf_counter(); data,stats=compress(grid,meta,a.ratio,a.strategy,priority.get('route',[]),priority.get('detour',[]))
        stats['compression_s']=time.perf_counter()-started
        if data: Path(a.output).write_bytes(data)
        save(a.output+'.json',stats); return
    launcher,sim=launch_physics(a)
    try:
        if a.command=='calibrate':
            initialize_robot(sim,a)
            if a.connection:
                from .calibration import calibrate
                if not a.bundle: parser.error('Connection calibration requires --bundle')
                b=MapBundle.load(a.bundle); original_map_hash=b.fingerprint; link=next(c for c in b.connections if c.id==a.connection)
                result=calibrate(sim,link,a.repetitions)
                save(a.output+'/capability.json',dict(result,connection=asdict(link),map_hash=original_map_hash,
                    model_hash=sim.profile.model_hash,controller_hash=sim.profile.controller_hash,profile=asdict(sim.profile)))
            else:
                for _ in range(int(a.seconds*10)): sim.step(.15,0.)
            save(a.output+'/robot_profile.json',asdict(sim.profile)); save(a.output+'/profile_evidence.json',sim.profile_evidence)
            save(a.output+'/physics_metrics.json',sim.truth_metrics())
        elif a.command=='navigate-building':
            if a.localization not in {'oracle','semantic_scan_match'}:
                raise ValueError('Multi-floor execution requires an explicit supported pose source')
            from .geometry import build_grid
            from .regions import RegionCompiler,CoordinateCompiler
            from .language import intent_from_record
            from .route_execution import MultiFloorExecutor
            initialize_robot(sim,a)
            if a.policy_map:
                if a.capability_record:raise ValueError('Budgeted policy must embed capabilities; outside records are forbidden')
                from .compression import load_building_policy
                b,grids,budget_profile,shared_compiler=load_building_policy(a.policy_map,a.mode=='index')
                if any(getattr(budget_profile,k)!=getattr(sim.profile,k) for k in ['model_hash','controller_hash']):raise ValueError('Budgeted robot/controller differs')
                if budget_profile.radius+1e-4<sim.profile.radius or budget_profile.height+1e-4<sim.profile.height:raise ValueError('Budgeted envelope too small')
                sim.profile=budget_profile;original_hash=b.metadata['source_map_hash']
                compilers={f:shared_compiler for f in grids}
            else:
                b=MapBundle.load(a.bundle);original_hash=b.fingerprint
            for path in a.capability_record:
                record=read(path)
                if record['map_hash']!=original_hash or record['model_hash']!=sim.profile.model_hash or record['controller_hash']!=sim.profile.controller_hash:
                    raise ValueError('Capability scene/robot/controller differs')
                if record['verified']:
                    connection=next(c for c in b.connections if c.id==record['connection']['id'])
                    connection.verified=True
                    sim.profile.capabilities.update(record['profile']['capabilities'])
            if any(c.verified and c.kind=='elevator' for c in b.connections): sim.install_elevator()
            if not a.policy_map:
                grids={f.id:build_grid(b,f.id,sim.profile,a.resolution,track_movable=bool(a.verification_config)) for f in b.floors}
                compilers={f:RegionCompiler(b,sim.profile,a.mode=='index','bbox' if a.mode=='bbox' else 'mesh') for f in grids}
            if a.events:
                from .dynamics import DynamicEvent
                sim.configure_events([DynamicEvent(**e) for e in read(a.events)])
            intent=intent_from_record(read(a.intent),b) if a.intent else GoalIntent('resolved',{'coordinate':a.goal})
            if a.goal: compilers[a.goal_floor]=CoordinateCompiler(a.goal)
            options={}
            if a.verification_config:
                from .verification_setup import setup
                options=setup(sim,grids,sim.profile,read(a.verification_config),a.start,a.floor)
            result=MultiFloorExecutor(sim,b,sim.profile,grids,compilers,**options).run(intent,a.start,a.floor,a.goal_floor,a.seconds)
            from .evaluation import score_physical_endpoint
            result['endpoint_score']=score_physical_endpoint(result,sim.truth_trajectory,a.goal,read(a.annotation) if a.annotation else None)
            save(a.output+'/result.json',result); save(a.output+'/physics_metrics.json',sim.truth_metrics())
            save(a.output+'/physical_trajectory.json',sim.truth_trajectory)
            save(a.output+'/config.json',dict(vars(a),source_hash=source_fingerprint(),map_hash=original_hash))
        else:
            from .geometry import build_grid
            from .regions import RegionCompiler,CoordinateCompiler
            from .language import intent_from_record
            from .navigation import Navigator,save_run
            initialize_robot(sim,a)
            if a.policy_map:
                from .compression import load_policy
                b,grid,budget_profile,compiler=load_policy(a.policy_map,a.mode=='index')
                if budget_profile.model_hash!=sim.profile.model_hash or budget_profile.controller_hash!=sim.profile.controller_hash:
                    raise ValueError('Budgeted map robot/controller differs from physical robot')
                if budget_profile.radius+1e-4<sim.profile.radius or budget_profile.height+1e-4<sim.profile.height:
                    raise ValueError('Budgeted collision envelope is smaller than current measured robot')
                sim.profile=budget_profile
                compiler.geometry_mode='bbox' if a.mode=='bbox' else 'mesh'
                if not a.intent: compiler=CoordinateCompiler(a.goal)
            else:
                b=MapBundle.load(a.bundle); grid=build_grid(b,a.floor,sim.profile,a.resolution,track_movable=bool(a.verification_config))
                compiler=(RegionCompiler(b,sim.profile,a.mode=='index','bbox' if a.mode=='bbox' else 'mesh') if a.intent else CoordinateCompiler(a.goal))
            intent=intent_from_record(read(a.intent),b) if a.intent else GoalIntent('resolved',{'coordinate':a.goal},source='coordinate_diagnostic')
            if a.events:
                from .dynamics import DynamicEvent
                sim.configure_events([DynamicEvent(**e) for e in read(a.events)])
            options={}
            if a.verification_config:
                from .verification_setup import setup
                options=setup(sim,{a.floor:grid},sim.profile,read(a.verification_config),a.start,a.floor)
            navigator=Navigator(sim,grid,sim.profile,compiler,a.localization,**options)
            result=navigator.run(intent,a.start,a.seconds)
            from .evaluation import score_physical_endpoint
            result['endpoint_score']=score_physical_endpoint(result,sim.truth_trajectory,a.goal,read(a.annotation) if a.annotation else None)
            save_run(a.output,result,dict(vars(a),source_hash=source_fingerprint(),map_hash=b.fingerprint,
                robot_hash=sim.profile.fingerprint),sim.truth_metrics()); save(a.output+'/robot_profile.json',asdict(sim.profile))
            save(a.output+'/physical_trajectory.json',sim.truth_trajectory)
    except BaseException as exc:
        import traceback
        traceback.print_exc();save(a.output+'/failure.json',{'type':type(exc).__name__,'message':str(exc)})
        raise
    finally: sim.close(); launcher.app.close()


if __name__=='__main__': main()
