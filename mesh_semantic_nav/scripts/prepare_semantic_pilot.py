"""Freeze role-based natural-language tasks and independent protocol silver labels.

This script neither calls an LLM nor runs navigation. It does NOT use
RegionCompiler outputs as labels. Semantic labels use raw-triangle analytic
relations; ground support/clearance/connectivity use the separately identified
common geometric grid protocol. These labels are not independent human GT.
"""
from pathlib import Path
from dataclasses import asdict
from collections import Counter, deque
import argparse
import copy
import hashlib
import json
import math
import re
import time
import numpy as np
import shapely
from shapely.geometry import mapping
from mesh_semantic_nav.bundle import MapBundle, file_hash
from mesh_semantic_nav.geometry import build_grid
from mesh_semantic_nav.scoring_geometry import AnalyticAnnotationScorer
from mesh_semantic_nav.types import RobotProfile


GROUP_COUNTS = {'basic': 6, 'multi_compound': 6, 'grounded': 4, 'negative': 4}
PROTOCOL = {
    'version': 1,
    'text_template_version': 3,
    'label_status': 'protocol_generated_silver_not_independent_human_ground_truth',
    'task_selection': 'fixed_templates_from_audited_roles_before_method_execution',
    'semantic_geometry': 'raw_triangle_projection_and_continuous_analytic_relations',
    'semantic_sampling': 'cell_centres_clipped_to_raw_floor_surface',
    'direction_boundary': 'continuous_centroid_half_plane_without_half_cell_offset',
    'ground_geometry': 'shared_build_grid_robot_envelope_protocol_not_physics_truth',
    'connectivity': 'four_neighbour_start_component_on_common_geometric_grid',
    'selector_distance': 'minimum_planar_distance_between_exact_entity_footprints',
    'selector_tie_tolerance_m': 0.02,
    'selector_numeric_comparison_epsilon_m': 1e-12,
    'empty_and_unreachable': 'retained_no_postselection',
    'paraphrases': 'three_deterministic_variants_per_intent_not_three_independent_tasks',
    'review_status': 'human_review_pending',
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def validate_scene_spec(scene, bundle):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', scene['id']):
        raise ValueError('Scene id must be a safe ASCII identifier')
    if scene.get('audit_status') != 'source_geometry_and_catalog_reviewed':
        raise ValueError('An explicitly audited scene-role configuration is required')
    if scene.get('split') not in {'development', 'held_out_pilot'}:
        raise ValueError('Declare development or held_out_pilot split before testing')
    roles = scene['roles']
    if len(set(roles[k] for k in ['primary', 'secondary', 'reference'])) != 3:
        raise ValueError('Primary, secondary and reference must be distinct entities')
    if len(set(roles['candidates'])) < 2 or len(set(roles['candidates'])) != len(roles['candidates']):
        raise ValueError('At least two distinct audited candidates are required')
    if not roles.get('candidate_label'):
        raise ValueError('An audited candidate category label is required')
    floor = scene['floor']
    if floor not in {f.id for f in bundle.floors}:
        raise ValueError('Unknown task floor')
    for eid in [roles[k] for k in ['primary', 'secondary', 'reference']] + roles['candidates']:
        if bundle.entity(eid).floor != floor:
            raise ValueError('Task role belongs to a different floor: ' + eid)
        if not len(bundle.triangles_for(eid)):
            raise ValueError('Task role has no geometry: ' + eid)
    start = scene['start_xyyaw']
    if len(start) != 3 or not np.isfinite(start).all():
        raise ValueError('Fixed finite [x,y,yaw] start required')
    catalog_terms = {str(x).strip().casefold() for e in bundle.entities for x in [e.id, e.label, *e.aliases]}
    for field in ['missing_object_label', 'missing_reference_label']:
        word = scene[field].strip()
        if not word or word.casefold() in catalog_terms:
            raise ValueError('Missing-entity label already occurs in audited catalog: ' + word)


def fixed_intents(scene, bundle):
    """Templates are fixed independently of region emptiness or method accuracy."""
    validate_scene_spec(scene, bundle)
    roles = scene['roles']
    first, second, reference = (roles[k] for k in ['primary', 'secondary', 'reference'])
    p, s, r = (bundle.entity(e).label for e in [first, second, reference])
    candidates = list(roles['candidates']); category = roles['candidate_label']
    candidate_labels = [bundle.entity(e).label for e in candidates]
    label_counts = Counter(candidate_labels)
    candidate_names = [label if label_counts[label] == 1 else f'{label}（目录ID：{eid}）'
                       for eid, label in zip(candidates, candidate_labels)]
    candidate_scope = '、'.join(candidate_names)
    yaw = float(scene['start_xyyaw'][2]); floor = scene['floor']
    entries = []

    def add(group, expression, descriptions, status=None, diagnostic=None):
        number = sum(x['group'] == group for x in entries)
        iid = f'{scene["id"]}_{group}_{number:02d}'
        assert len(descriptions) == 3 and len(set(descriptions)) == 3
        entries.append({'id': iid, 'intent_id': iid, 'scene_id': scene['id'],
            'split': scene['split'], 'group': group, 'expression': expression,
            'paraphrases': descriptions, 'declared_status': status,
            'ambiguity_or_missing_reason': diagnostic, 'floor': floor,
            'start_xyyaw': list(scene['start_xyyaw']),
            'execution_constraints': {'on_floor': floor, 'exclude_anchor_interior': True,
                'require_robot_support_and_clearance': True, 'require_reachable_from_start': True}})

    def rel(op, anchors, **kw):
        return {'op': op, 'anchors': anchors, **kw}

    add('basic', rel('near', [first], distance=.75),
        [f'去{p}附近，距离它不超过0.75米。', f'在{p}周围0.75米以内找一处地面停下。', f'请移动到离{p}至多0.75米的位置。'])
    add('basic', rel('near', [second], distance=.6),
        [f'到{ s }附近0.6米以内。', f'请停在距{s}不超过0.6米的地方。', f'找一处靠近{s}的地面，最大距离0.6米。'])
    add('basic', rel('front', [first], frame='world', distance=.9),
        [f'以地图正X为前方，去{p}前方0.9米以内。', f'请到{p}的地图正X一侧，离它不超过0.9米。', f'在地图坐标系下，找{p}前侧0.9米内的地面。'])
    add('basic', rel('behind', [second], frame='world', distance=.9),
        [f'以地图正X为前方，去{s}后方0.9米以内。', f'请到{s}的地图负X一侧，距离不超过0.9米。', f'按地图坐标的前后定义，在{s}后侧0.9米内停下。'])
    add('basic', rel('left', [reference], frame='world', distance=.8),
        [f'以地图正Y为左方，去{r}左侧0.8米内。', f'请到{r}的地图正Y一侧，离它不超过0.8米。', f'按地图坐标，选择{r}左边0.8米内的地面。'])
    add('basic', rel('right', [first], frame='start_view', yaw=yaw, distance=.7),
        [f'以机器人起点朝向为前方，去{p}右侧0.7米内。', f'按机器人出发时的视角，在{p}右边0.7米以内停下。', f'固定使用起点朝向来判断左右，请到{p}右边，距离至多0.7米。'])

    nearest = {'select': 'nearest', 'candidates': candidates, 'reference': reference}
    farthest = {'select': 'farthest', 'candidates': candidates, 'reference': reference}
    add('multi_compound', rel('near', [nearest], distance=.75),
        [f'只在{candidate_scope}中选离{r}最近的那一个，到它附近0.75米内。', f'候选仅限{candidate_scope}；请找到其中最靠近{r}的那个，再停在它周围0.75米内。', f'从{candidate_scope}这组明确候选中，去距离{r}最小的那个旁，保持0.75米以内。'])
    add('multi_compound', rel('near', [farthest], distance=.75),
        [f'只在{candidate_scope}中选离{r}最远的那个，到它附近0.75米内。', f'候选仅为{candidate_scope}；选其中距离{r}最大的那个，在它旁边0.75米内停下。', f'在{candidate_scope}这组候选里，找到最不靠近{r}的那个，移动到它周围0.75米以内。'])
    add('multi_compound', rel('between', [first, second], width=.5),
        [f'去{p}和{s}之间，使用0.5米宽的两物体间通带。', f'请在{p}与{s}之间停下，目标带宽为0.5米。', f'选择连接{p}和{s}最近边界的中间地面，通带总宽0.5米。'])
    add('multi_compound', {'op':'and', 'children':[
        rel('near',[first],distance=1.2), rel('left',[reference],frame='world',distance=1.2)]},
        [f'去距{p}不超过 1.2 米、同时在{r}地图左侧 1.2 米内的地面。', f'目标须同时靠近{p}和{r}，都在1.2米内，并位于{r}的地图正Y一侧。', f'请找{p}周围1.2米与{r}地图左侧1.2米范围的交集。'])
    add('multi_compound', {'op':'and', 'children':[
        rel('near',[second],distance=1.1), rel('behind',[first],frame='world',distance=1.3)]},
        [f'到{s}附近 1.1 米以内且处于{p}地图后侧 1.3 米以内的地方。', f'找同时满足靠近{s}不超过1.1米、在{p}地图负X侧不超过1.3米的地面。', f'请停在{s}附近1.1米范围与{p}地图后方1.3米范围的重叠处。'])
    add('multi_compound', rel('end_near',[first,reference],distance=.75,width=.3),
        [f'到{p}靠近{r}的一端附近；端部宽0.3米，距离不超过0.75米。', f'请选{p}朝向{r}那一端的0.3米端部带，在它附近0.75米内停下。', f'找{p}更靠近{r}的端头，按0.3米端部范围、0.75米距离寻找地面。'])

    add('grounded', rel('near',[first],distance=.25),
        [f'在{p}周围 0.25 米以内找机器人能安全站稳的地面，不能进入家具内部。', f'请靠近{p}至 0.25 米内，但必须满足机器人支撑和净空条件。', f'目标在{p}旁边 0.25 米内；若没有安全停靠的地面，应报告没有可执行目标。'])
    add('grounded', rel('near',[reference],distance=.45),
        [f'到{r}周围 0.45 米内、从当前起点可达的安全地面。', f'请在{r}旁边 0.45 米内选择能实际走到的停靠位置。', f'找{r}周围 0.45 米范围内的可达地面；不能把障碍物上面当作目标。'])
    add('grounded', rel('between',[second,reference],width=.3),
        [f'去{s}与{r}之间0.3米宽的通带，目标必须能容纳机器人安全停靠。', f'请在{s}和{r}中间的0.3米宽区域找安全地面，没有就报告不可执行。', f'沿{s}与{r}最近边界间0.3米宽的目标带选停靠区，须满足地面支撑和净空。'])
    add('grounded', {'op':'and','children':[
        rel('near',[first],distance=.65),rel('near',[reference],distance=1.8)]},
        [f'找同时距{p}不超过 0.65 米、距{r}不超过 1.8 米，并从起点可达的安全地面。', f'停靠点要靠近{p}且在{r}周围 1.8 米范围内：前者距离上限为 0.65 米，且机器人能走到。', f'请选择{p}周围 0.65 米范围和{r}周围 1.8 米范围交集中的可执行地面；空集应明确报告。'])

    absent = scene['missing_object_label']; absent_ref = scene['missing_reference_label']
    add('negative', rel('near',['__missing_object__'],distance=.75),
        [f'去{absent}附近0.75米以内。', f'请停在{absent}旁边，距离不超过0.75米。', f'找到{absent}，移动到它周围0.75米内。'],
        status='entity_not_found',diagnostic={'missing_label':absent})
    add('negative', rel('near',[{'select':'nearest','candidates':candidates,'reference':'__missing_reference__'}],distance=.75),
        [f'只在{candidate_scope}中，去离{absent_ref}最近的那个附近0.75米内。', f'候选仅限{candidate_scope}；找其中最靠近{absent_ref}的那个，停在它旁边0.75米以内。', f'以{absent_ref}为参照，只从{candidate_scope}中选最近的那个，并到其周围0.75米内。'],
        status='entity_not_found',diagnostic={'missing_reference_label':absent_ref})
    add('negative', None,
        [f'去那个{category}附近。', f'请到指定的{category}旁边停下。', f'目的地是刚才提到的那个{category}旁边。'],
        status='needs_clarification',diagnostic={'type':'ambiguous_instance','candidates':candidates})
    add('negative', None,
        [f'去{p}左边。', f'请到{p}的左侧停下。', f'目的地是{p}左手边的地面。'],
        status='needs_clarification',diagnostic={'type':'unspecified_reference_frame'})
    assert Counter(x['group'] for x in entries) == Counter(GROUP_COUNTS)
    return entries


def independent_resolve(expression, bundle, scorer, tie_tolerance=.02):
    """Independent selector oracle; does not import semantic_tools or compiler."""
    trace = []
    result = copy.deepcopy(expression)
    if result is None:
        return None, 'needs_clarification', trace

    def visit(expr):
        if expr['op'] == 'and':
            expr['children'] = [visit(child) for child in expr['children']]
        else:
            anchors = []
            for raw in expr['anchors']:
                if isinstance(raw, str):
                    bundle.entity(raw)
                    anchors.append(raw)
                    continue
                if raw.get('select') not in {'nearest','farthest'} or len(set(raw.get('candidates',[])))<1:
                    raise ValueError('invalid_selector')
                ref = bundle.entity(raw['reference'])
                candidates = [bundle.entity(e) for e in raw['candidates']]
                if any(e.floor != ref.floor for e in candidates):
                    raise ValueError('cross_floor_selector')
                distances = [(e.id, float(scorer.projection(e.id).distance(scorer.projection(ref.id)))) for e in candidates]
                ordered = sorted(distances, key=lambda x: (x[1] if raw['select']=='nearest' else -x[1], x[0]))
                trace.append({'selector':copy.deepcopy(raw),'distances_m':dict(distances),
                              'tie_tolerance_m':tie_tolerance})
                if len(ordered)>1 and abs(ordered[0][1]-ordered[1][1]) <= tie_tolerance + 1e-12:
                    raise RuntimeError('selector_distance_tie')
                anchors.append(ordered[0][0])
            expr['anchors'] = anchors
            if len({bundle.entity(e).floor for e in anchors}) > 1:
                raise ValueError('cross_floor_relation')
            if expr['op'] in {'front','behind','left','right'}:
                frame = expr.get('frame')
                if frame not in {'world','object','start_view'}:
                    raise RuntimeError('missing_reference_frame')
                if frame == 'object' and bundle.entity(anchors[0]).yaw is None:
                    raise RuntimeError('unknown_object_orientation')
                if frame == 'start_view' and not isinstance(expr.get('yaw'),(int,float)):
                    raise RuntimeError('unknown_start_yaw')
        return expr

    try:
        return visit(result), 'resolved', trace
    except KeyError as exc:
        trace.append({'error':str(exc)}); return None, 'entity_not_found', trace
    except RuntimeError as exc:
        trace.append({'error':str(exc)}); return None, 'needs_clarification', trace
    except (ValueError, TypeError) as exc:
        trace.append({'error':str(exc)}); return None, 'parse_error', trace


def analytic_mask(expression, grid, scorer):
    """Vectorized implementation of the scorer's continuous-point protocol."""
    x,y = grid.centers(); points = shapely.points(x,y)

    def evaluate(expr):
        op = expr['op']
        if op=='and': return np.logical_and.reduce([evaluate(c) for c in expr['children']])
        shape = scorer.projection(expr['anchors'][0])
        center = np.asarray(shape.centroid.coords[0])
        outside = ~shapely.covers(shape,points)
        near = outside & (shapely.distance(points,shape)<=float(expr.get('distance',.75)))
        if op=='near':return near
        if op in {'front','behind','left','right'}:
            frame=expr['frame']
            yaw=scorer.bundle.entity(expr['anchors'][0]).yaw if frame=='object' else 0. if frame=='world' else expr['yaw']
            if yaw is None:raise RuntimeError('unknown_object_orientation')
            direction=np.array([math.cos(yaw),math.sin(yaw)])
            if op=='behind':direction=-direction
            if op in {'left','right'}:direction=np.array([-direction[1],direction[0]])*(1 if op=='left' else -1)
            return near & ((x-center[0])*direction[0]+(y-center[1])*direction[1]>=0.)
        other=scorer.projection(expr['anchors'][1])
        if op=='between':
            segment=shapely.shortest_line(shape,other)
            if segment.length<1e-8:return np.zeros_like(x,dtype=bool)
            ab=np.asarray(segment.coords);v=ab[1]-ab[0]
            t=((x-ab[0,0])*v[0]+(y-ab[0,1])*v[1])/(v@v)
            return outside & ~shapely.covers(other,points) & (t>=0.) & (t<=1.) & (shapely.distance(points,segment)<=float(expr.get('width',.5))/2)
        if op=='end_near':
            rect=shape.minimum_rotated_rectangle
            if rect.geom_type!='Polygon':raise RuntimeError('degenerate_object_end')
            corners=np.asarray(rect.exterior.coords)[:4]
            edges=np.roll(corners,-1,axis=0)-corners
            axis=edges[np.argmax(np.linalg.norm(edges,axis=1))]
            if np.linalg.norm(axis)<1e-12:raise RuntimeError('degenerate_object_end')
            axis/=np.linalg.norm(axis)
            toward=float((np.asarray(other.centroid.coords[0])-center)@axis)
            if abs(toward)<1e-6:raise RuntimeError('ambiguous_reference_end')
            axis*=np.sign(toward)
            threshold=np.max((corners-center)@axis)-float(expr.get('width',.3))
            return near & ((x-center[0])*axis[0]+(y-center[1])*axis[1]>=threshold)
        raise ValueError('unsupported_relation')

    floor=next(f for f in scorer.bundle.floors if f.id==grid.floor)
    raw_floor=shapely.union_all([scorer.projection(e) for e in floor.entity_ids])
    return evaluate(expression) & shapely.covers(raw_floor,points)


def reachable_component(free, start):
    result=np.zeros_like(free,dtype=bool)
    r,c=start
    if not (0<=r<free.shape[0] and 0<=c<free.shape[1] and free[r,c]):return result
    todo=deque([(r,c)]);result[r,c]=True
    while todo:
        row,col=todo.popleft()
        for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            rr,cc=row+dr,col+dc
            if 0<=rr<free.shape[0] and 0<=cc<free.shape[1] and free[rr,cc] and not result[rr,cc]:
                result[rr,cc]=True;todo.append((rr,cc))
    return result


def mask_geometry(mask, grid):
    rows,cols=np.nonzero(mask)
    if not len(rows):return None
    x=grid.origin[0]+cols*grid.resolution;y=grid.origin[1]+rows*grid.resolution
    return mapping(shapely.union_all(shapely.box(x,y,x+grid.resolution,y+grid.resolution)))


def render_preview(path, scene_id, intents, arrays, grid):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig,axes=plt.subplots(5,4,figsize=(15,16),sharex=True,sharey=True)
    extent=[grid.origin[0],grid.origin[0]+grid.supported.shape[1]*grid.resolution,
            grid.origin[1],grid.origin[1]+grid.supported.shape[0]*grid.resolution]
    for ax,intent in zip(axes.flat,intents):
        ax.imshow(grid.static_blocked,origin='lower',extent=extent,cmap='Greys',vmin=0,vmax=2,interpolation='nearest')
        key=intent['oracle_key'];display=np.zeros_like(grid.supported,dtype=int)
        for i,layer in enumerate(['semantic','standable','reachable'],1):display[arrays[f'{key}__{layer}']]=i
        ax.imshow(np.ma.masked_equal(display,0),origin='lower',extent=extent,
            cmap=ListedColormap(['#f0c94b','#59a4d0','#18a77a']),vmin=1,vmax=3,alpha=.8,interpolation='nearest')
        ax.plot(intent['start_xyyaw'][0],intent['start_xyyaw'][1],'rx',markersize=5)
        ax.set_title(intent['id'].replace(scene_id+'_','')+'\n'+intent['expected_status']+' / '+intent['expected_region_status'],fontsize=8)
        ax.set_aspect('equal');ax.tick_params(labelsize=6)
    fig.suptitle(f'{scene_id}: protocol silver labels, human review pending\nYellow=semantic; blue=standable; green=reachable; red X=start',fontsize=12)
    fig.tight_layout(rect=[0,0,.995,.96]);fig.savefig(path,dpi=140);plt.close(fig)


def prepare_scene(scene,bundle,robot,out,resolution=.08,preview=True):
    specs=fixed_intents(scene,bundle)
    out.mkdir(parents=True,exist_ok=False)
    scorer=AnalyticAnnotationScorer(bundle)
    start_time=time.perf_counter()
    grid=build_grid(bundle,scene['floor'],robot,resolution)
    grid_s=time.perf_counter()-start_time
    connected=reachable_component(grid.free,grid.cell(scene['start_xyyaw'][:2]))
    arrays={};intents=[];tasks=[];features=[]
    for spec in specs:
        canonical,status,trace=independent_resolve(spec['expression'],bundle,scorer)
        if spec['declared_status'] is not None:
            if spec['expression'] is not None and status!=spec['declared_status']:
                raise AssertionError('Negative protocol disagrees with independent resolver')
            status=spec['declared_status']
        semantic=np.zeros_like(grid.supported)
        if status=='resolved':
            try:semantic=analytic_mask(canonical,grid,scorer)
            except RuntimeError as exc:
                status='needs_clarification';canonical=None;trace.append({'error':str(exc)})
        standable=semantic & grid.free
        reachable=standable & connected
        region_status=('not_applicable' if status!='resolved' else 'valid' if reachable.any() else
                       'no_known_route' if standable.any() else 'no_safe_stance' if semantic.any() else 'empty_semantic')
        iid=spec['intent_id'];key=iid
        intent={**spec,'canonical_expression':canonical if status=='resolved' else None,
            'expected_status':status,'expected_region_status':region_status,'selector_oracle_trace':trace,
            'oracle_key':key,'oracle_npz':f'{scene["id"]}/oracle_masks.npz',
            'gold_provenance':PROTOCOL['label_status'],'human_review_status':'pending',
            'cell_counts':{'semantic':int(semantic.sum()),'standable':int(standable.sum()),'reachable':int(reachable.sum())}}
        for layer,mask in [('semantic',semantic),('standable',standable),('reachable',reachable)]:
            arrays[f'{key}__{layer}']=mask
            features.append({'type':'Feature','properties':{'intent_id':iid,'layer':layer,'status':region_status,
                 'geometry_role':'raster_preview_not_exact_continuous_boundary','resolution_m':resolution},
                 'geometry':mask_geometry(mask,grid)})
        intents.append(intent)
        for variant,text in enumerate(spec['paraphrases']):
            task={k:copy.deepcopy(v) for k,v in intent.items() if k!='paraphrases'}
            task.update(id=f'{iid}_v{variant}',variant=variant,instruction=text)
            tasks.append(task)
    np.savez_compressed(out/'oracle_masks.npz',**arrays)
    np.savez_compressed(out/'grid.npz',supported=grid.supported,static_blocked=grid.static_blocked,
        dynamic_blocked=grid.dynamic_blocked,origin=grid.origin,resolution=grid.resolution,z=grid.z,floor=grid.floor)
    write_json(out/'review.geojson',{'type':'FeatureCollection','features':features})
    write_json(out/'tasks.json',{'schema':1,'scene_id':scene['id'],'protocol':PROTOCOL,'intents':intents,'tasks':tasks})
    if preview:render_preview(out/'review_overview.png',scene['id'],intents,arrays,grid)
    manifest={'scene_id':scene['id'],'map_hash':bundle.fingerprint,'robot':asdict(robot),
        'roles':scene['roles'],'split':scene['split'],'audit_status':scene['audit_status'],
        'intents':len(intents),'utterances':len(tasks),'group_intents':dict(Counter(x['group'] for x in intents)),
        'expected_status_counts':dict(Counter(x['expected_status'] for x in intents)),
        'expected_region_status_counts':dict(Counter(x['expected_region_status'] for x in intents)),
        'resolution_m':resolution,'grid_build_s':grid_s,'grid_shape':list(grid.supported.shape),
        'start_component_cells':int(connected.sum()),'semantic_oracle':PROTOCOL,
        'files':{p.name:file_hash(p) for p in out.iterdir() if p.is_file()}}
    write_json(out/'manifest.json',manifest)
    lines=['# 协议化银标核验', '', '**这些不是独立人工语义真值。**', '',
        '地图实体角色来自审计目录；指令按预先固定模板生成，未根据被测算法、空区域或可达结果筛选。',
        '黄=语义区域，蓝=满足共享机器人支撑/净空协议，绿=共享栅格中从固定起点可达。红叉=起点。',
        '方向按连续半平面评分，与执行器保守的半格边界不同；预览是栅格单元并集，不是精确连续边界。',
        '请检查实体身份、参照系、最近/最远关系、语句含义和目标地面；用独立审核记录接受或修改。',
        '支持/净空/连通条件使用公共几何栅格，不是独立物理真值；解析失败、空区域和不可达任务均保留。', '',
        '|意图|首条表述|期望解析|区域状态|语义/可站立/可达格数|人工审核|','|---|---|---|---|---|---|']
    for v in intents:
        c=v['cell_counts'];lines.append(f'|{v["id"]}|{v["paraphrases"][0]}|{v["expected_status"]}|{v["expected_region_status"]}|{c["semantic"]}/{c["standable"]}/{c["reachable"]}|待核验|')
    (out/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return intents,tasks,manifest


def prepare(config_path, output, resolution=.08, preview=True):
    config_path=Path(config_path);config=json.loads(config_path.read_text(encoding='utf-8'))
    if config.get('schema')!=1:raise ValueError('Unsupported scene-role configuration schema')
    scenes=config['scenes'];ids=[s['id'] for s in scenes]
    if not scenes or len(set(ids))!=len(ids):raise ValueError('Nonempty distinct scene ids required')
    if not 0<resolution<=.25:raise ValueError('Invalid resolution')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    write_json(out/'frozen_scene_roles.json',config)
    all_intents=[];all_tasks=[];manifests=[];smoke=[]
    for scene in scenes:
        bundle_path=Path(scene['bundle']);robot_path=Path(scene['robot_profile'])
        if not bundle_path.is_absolute():bundle_path=config_path.parent/bundle_path
        if not robot_path.is_absolute():robot_path=config_path.parent/robot_path
        bundle=MapBundle.load(bundle_path)
        robot=RobotProfile(**json.loads(robot_path.read_text(encoding='utf-8')))
        intents,tasks,manifest=prepare_scene(scene,bundle,robot,out/scene['id'],resolution,preview)
        all_intents+=intents;all_tasks+=tasks;manifests.append(manifest)
        for group in GROUP_COUNTS:
            smoke.append(next(t for t in tasks if t['group']==group and t['variant']==0))
    payload={'schema':1,'protocol':PROTOCOL,'scenes':manifests,'intents':all_intents,'tasks':all_tasks,
        'counts':{'scenes':len(scenes),'independent_intents':len(all_intents),'utterances':len(all_tasks)},
        'config_sha256':file_hash(config_path),'generation_api_calls':0,'physics_tasks':0}
    write_json(out/'tasks.json',payload)
    write_json(out/'smoke.json',{'schema':1,'selection':'first intent in each preregistered group, variant 0, before any method run',
        'task_manifest_sha256':file_hash(out/'tasks.json'),'tasks':smoke,'task_ids':[t['id'] for t in smoke],
        'expected_count':4*len(scenes),'scope':'stratified_smoke_not_full_pilot_accuracy_estimate'})
    write_json(out/'dataset_manifest.json',{'schema':1,'task_manifest_sha256':file_hash(out/'tasks.json'),
        'smoke_sha256':file_hash(out/'smoke.json'),'scene_manifest_sha256':{s['id']:file_hash(out/s['id']/'manifest.json') for s in scenes},
        'gold_status':PROTOCOL['label_status'],'counts':payload['counts'],'generated_by':file_hash(__file__),
        'api_calls':0,'new_physics_tasks':0})
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--resolution',type=float,default=.08)
    p.add_argument('--no-preview',action='store_true',help='Unit-test/data-only mode; production review uses previews')
    a=p.parse_args();data=prepare(a.config,a.output,a.resolution,not a.no_preview)
    print(json.dumps({'output':a.output,**data['counts'],'api_calls':0,'physics_tasks':0},ensure_ascii=False))


if __name__=='__main__':main()
