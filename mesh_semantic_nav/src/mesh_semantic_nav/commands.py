"""Extended CLI commands kept separate from simulator imports."""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import time


def extended_main(argv):
    from .cli import read,save,profile
    from .bundle import MapBundle
    parser=argparse.ArgumentParser(prog='meshnav '+argv[0])
    command=argv[0]
    if command=='import-mp3d':
        parser.add_argument('--ply',required=True); parser.add_argument('--house',required=True); parser.add_argument('--output',required=True)
        a=parser.parse_args(argv[1:]); from .mp3d import import_mp3d
        bundle,report=import_mp3d(a.ply,a.house); bundle.save(a.output); save(a.output+'/migration.json',report); return
    parser.add_argument('--bundle',required=True); parser.add_argument('--output',required=True)
    if command=='annotate':
        parser.add_argument('--geojson',required=True); a=parser.parse_args(argv[1:])
        from .annotations import import_annotations
        import_annotations(a.geojson,MapBundle.load(a.bundle),a.output); return
    if command in {'parse','agent'}:
        parser.add_argument('--text',required=True); parser.add_argument('--adapter',choices=['rule','manual','gpt'],default='gpt')
        parser.add_argument('--manual'); parser.add_argument('--gpt-config'); parser.add_argument('--cache'); parser.add_argument('--ledger')
        parser.add_argument('--frame',choices=['world','object','start_view'],default='world'); parser.add_argument('--yaw',type=float,default=0.)
        parser.add_argument('--reference-pose',type=float,nargs=4)
        if command=='agent':parser.add_argument('--capability-record',action='append',default=[])
    if command!='parse':
        parser.add_argument('--profile',required=True); parser.add_argument('--floor',default='0'); parser.add_argument('--resolution',type=float,default=.05)
        parser.add_argument('--start',type=float,nargs=2,default=[0,0])
    if command=='replay': parser.add_argument('--observations',required=True); parser.add_argument('--intent',required=True)
    if command=='compress-building':
        parser.add_argument('--ratio',type=float,required=True); parser.add_argument('--strategy',choices=['geometry','route','route_detour'],required=True)
        parser.add_argument('--static-route-pairs')
        parser.add_argument('--capability-record',action='append',default=[])
    a=parser.parse_args(argv[1:]); bundle=MapBundle.load(a.bundle)
    if command in {'parse','agent'}:
        from .language import RuleParser,ManualParser,GPTClient,BudgetLedger
        frame={'kind':a.frame,'yaw':a.yaw}
        if a.frame=='start_view':
            if a.reference_pose is None: parser.error('start_view requires --reference-pose X Y YAW Z')
            frame['pose']=a.reference_pose; frame['yaw']=a.reference_pose[2]
        if command=='parse' and a.adapter=='rule':
            save(a.output,asdict(RuleParser().parse(a.text,bundle,{'frame':a.frame,'yaw':frame['yaw']}))); return
        if command=='parse' and a.adapter=='manual':
            if not a.manual: parser.error('--manual is required')
            save(a.output,asdict(ManualParser().parse(read(a.manual),bundle,a.text))); return
        if not all([a.gpt_config,a.cache,a.ledger]): parser.error('GPT requires config, cache and shared ledger paths')
        client=GPTClient(a.cache,BudgetLedger(a.ledger,5.),read(a.gpt_config))
        if command=='parse': save(a.output,asdict(client.parse(a.text,bundle,frame))); return
    from .geometry import build_grid,GeometryStore
    robot=profile(a.profile)
    if command=='agent':
        original_hash=bundle.fingerprint
        for path in a.capability_record:
            record=read(path)
            if record['map_hash']!=original_hash or any(record[k]!=getattr(robot,k) for k in ['model_hash','controller_hash']):raise ValueError('Agent capability provenance mismatch')
            if record['verified']:
                next(c for c in bundle.connections if c.id==record['connection']['id']).verified=True
                robot.capabilities.update(record['profile']['capabilities'])
    if command=='compress-building':
        from .compression import compress_building,static_route_priorities
        original_hash=bundle.fingerprint;started=time.perf_counter()
        for path in a.capability_record:
            record=read(path)
            if record['map_hash']!=original_hash or any(record[k]!=getattr(robot,k) for k in ['model_hash','controller_hash']):raise ValueError('Capability provenance mismatch')
            if record['verified']:
                connection=next(c for c in bundle.connections if c.id==record['connection']['id']);connection.verified=True
                robot.capabilities.update(record['profile']['capabilities'])
        grids={f.id:build_grid(bundle,f.id,robot,a.resolution) for f in bundle.floors}
        pairs=read(a.static_route_pairs) if a.static_route_pairs else {}
        priors={floor:static_route_priorities(g,[(g.cell(p[0]),g.cell(p[1])) for p in pairs.get(floor,[])]) for floor,g in grids.items()}
        store=GeometryStore(bundle); metadata={'source_map_hash':original_hash,'catalog':bundle.catalog,'profile':asdict(robot),
            'geometry':{e.id:store.footprint(e.id).wkb_hex for e in bundle.entities},'connections':[asdict(c) for c in bundle.connections]}
        data,stats=compress_building(grids,metadata,a.ratio,a.strategy,priors)
        stats['compression_s']=time.perf_counter()-started
        if data: Path(a.output).write_bytes(data)
        save(a.output+'.json',stats); return
    grid=build_grid(bundle,a.floor,robot,a.resolution)
    if command=='agent':
        from .agent import BoundedAgent,NavigationTools
        from .regions import RegionCompiler
        from .planning import RegionPlanner
        building={f.id:(grid if f.id==a.floor else build_grid(bundle,f.id,robot,a.resolution)) for f in bundle.floors}
        compilers={f:RegionCompiler(bundle,robot,True) for f in building}
        tools=NavigationTools(bundle,grid,compilers[a.floor],RegionPlanner(),grid.cell(a.start),building,compilers)
        result=BoundedAgent(client).run(a.text,tools,frame)
        save(a.output,result)
        if result.get('status')=='resolved' and result.get('intent'):
            save(a.output+'.intent.json',result['intent'])
        return
    if command=='replay':
        import copy
        from .evaluation import replay
        from .language import intent_from_record
        records=[json.loads(s) for s in Path(a.observations).read_text(encoding='utf-8').splitlines() if s.strip()]
        result=replay(bundle,lambda:copy.deepcopy(grid),robot,intent_from_record(read(a.intent),bundle),grid.cell(a.start),records)
        save(a.output,result); return
    parser.error('Unknown command')
