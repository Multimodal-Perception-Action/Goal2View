"""Independent GEOMETRIC DRAFTS for human review, never benchmark ground truth.

Reads source triangles directly. Does not import RegionCompiler/GeometryStore,
predicted masks, navigation results, or winning method outputs. Same task
relation conventions are disclosed; independent implementation is not human GT.
"""
from pathlib import Path
import argparse,json,csv
import numpy as np
import shapely
from shapely.geometry import Polygon,box,mapping,LineString
from mesh_semantic_nav.bundle import MapBundle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as Patch
from matplotlib.collections import PatchCollection
from matplotlib import font_manager

p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--tasks',required=True)
p.add_argument('--output',required=True);p.add_argument('--font');a=p.parse_args()
if a.font:font_manager.fontManager.addfont(a.font);plt.rcParams['font.family']=font_manager.FontProperties(fname=a.font).get_name()
plt.rcParams['axes.unicode_minus']=False
out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
b=MapBundle.load(a.bundle);tasks=json.loads(Path(a.tasks).read_text())['tasks'];unique={}
for t in tasks:
    if t.get('condition')=='static':unique.setdefault(t['annotation_id'],t)

def project_raw(eid):
    triangles=b.triangles_for(eid)[:,:,:2]
    cross=(triangles[:,1,0]-triangles[:,0,0])*(triangles[:,2,1]-triangles[:,0,1])-(triangles[:,1,1]-triangles[:,0,1])*(triangles[:,2,0]-triangles[:,0,0])
    pieces=shapely.polygons(triangles[np.abs(cross)>1e-10])
    return shapely.union_all([shapely.union_all(pieces[i:i+2048]) for i in range(0,len(pieces),2048)])

anchors=set(e for t in unique.values() for e in t['gold_intent']['expression']['anchors'])
raw={e:project_raw(e) for e in sorted(anchors)}
floor=shapely.union_all([project_raw(e) for e in b.floors[0].entity_ids])
bounds=floor.bounds;extent=box(bounds[0]-5,bounds[1]-5,bounds[2]+5,bounds[3]+5)

def draft(expr):
    geom=raw[expr['anchors'][0]];center=np.array([geom.centroid.x,geom.centroid.y]);op=expr['op']
    area=geom.buffer(expr.get('distance',.75),quad_segs=64).difference(geom)
    if op in {'front','right'}:
        assert expr['frame']=='world'
        half=box(center[0],bounds[1]-5,bounds[2]+5,bounds[3]+5) if op=='front' else box(bounds[0]-5,bounds[1]-5,bounds[2]+5,center[1])
        area=area.intersection(half)
    elif op=='between':
        other=raw[expr['anchors'][1]];segment=shapely.shortest_line(geom,other)
        area=segment.buffer(expr.get('width',.5)/2,cap_style='flat').difference(geom.union(other))
    elif op=='end_near':
        rect=np.array(geom.minimum_rotated_rectangle.exterior.coords)[:4]
        edges=np.roll(rect,-1,axis=0)-rect;axis=edges[np.argmax(np.linalg.norm(edges,axis=1))];axis/=np.linalg.norm(axis)
        other=raw[expr['anchors'][1]];axis*=np.sign(np.dot(np.array(other.centroid.coords[0])-center,axis))
        threshold=np.max((rect-center)@axis)-expr.get('width',.3)
        normal=np.array([-axis[1],axis[0]]);origin=center+axis*threshold
        half=Polygon([origin-normal*20,origin+normal*20,origin+normal*20+axis*20,origin-normal*20+axis*20])
        area=area.intersection(half)
    elif op!='near':raise ValueError('Draft relation not independently implemented: '+op)
    return area.intersection(floor)

def polygons(g):
    if g.geom_type=='Polygon':yield g
    elif hasattr(g,'geoms'):
        for child in g.geoms:yield from polygons(child)

features=[]
for aid,t in unique.items():
    features.append({'type':'Feature','properties':{'id':aid,'instruction':t['instruction'],'floor':'0',
        'provenance':'independent_geometry_draft_pending_human_review','review_status':'pending',
        'expression_to_review':t['gold_intent']['expression'],'notes':'黄色仅为候选语义范围；不是算法预测，也尚不是人工真值。'},
        'geometry':mapping(draft(t['gold_intent']['expression']))})
data={'type':'FeatureCollection','map_hash':b.fingerprint,'annotator':'','reviewed_at':'',
    'protocol':{'near_distance_m':.75,'between_width_m':.5,'end_width_m':.3,'world_front':'+X','world_right':'-Y',
        'orientation':'object headings remain unknown','target_layer':'semantic_ground_region_before_robot_collision_filter'},
    'features':features}
(out/'review-draft.geojson').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
with (out/'review-decisions.csv').open('w',newline='',encoding='utf-8-sig') as stream:
    writer=csv.writer(stream);writer.writerow(['id','instruction','entity_correct','relation_correct','region_correct','decision','notes'])
    for f in features:writer.writerow([f['properties']['id'],f['properties']['instruction'],'','','','pending',''])

def draw(ax,feature,small=False):
    region=shapely.geometry.shape(feature['geometry']);aid=feature['properties']['id']
    for poly in polygons(floor):ax.add_patch(Patch(np.array(poly.exterior.coords),facecolor='#fafafa',edgecolor='#24363c',lw=.8))
    for poly in polygons(region):
        ax.add_patch(Patch(np.array(poly.exterior.coords),facecolor='#efc56d',edgecolor='#a96e14',alpha=.7,lw=.5))
        for ring in poly.interiors:ax.add_patch(Patch(np.array(ring.coords),facecolor='#fafafa',edgecolor='none'))
    expr=feature['properties']['expression_to_review'];referenced=set(expr['anchors'])
    for eid,geom in raw.items():
        for poly in polygons(geom):ax.add_patch(Patch(np.array(poly.exterior.coords),facecolor='#738d95' if eid in referenced else '#d7dfe2',edgecolor='#56717a',lw=.5))
        if eid in referenced:
            point=geom.representative_point();ax.text(point.x,point.y,eid,fontsize=5 if small else 8,ha='center',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
    starts=[t['start'] for t in tasks if t.get('condition')=='static' and t.get('annotation_id')==aid]
    ax.scatter([s[0] for s in starts],[s[1] for s in starts],marker='^',s=12 if small else 35,c='#178178',zorder=10)
    ax.set_xlim(bounds[0]-.1,bounds[2]+.1);ax.set_ylim(bounds[1]-.1,bounds[3]+.1);ax.set_aspect('equal')
    title=aid+' | '+feature['properties']['instruction'] if a.font else aid+' | '+expr['op']
    ax.set_title(title,fontsize=8 if small else 13);ax.set_xlabel('World X / m',fontsize=7 if small else 10);ax.set_ylabel('World Y / m',fontsize=7 if small else 10)
    ax.tick_params(labelsize=6 if small else 9)

fig,axes=plt.subplots(4,3,figsize=(13,17),constrained_layout=True)
for ax,f in zip(axes.ravel(),features):draw(ax,f,True)
fig.suptitle('独立候选标注 · 待人工核验（黄色为语义范围，三角为起点）' if a.font else 'INDEPENDENT DRAFTS / HUMAN REVIEW PENDING',fontsize=15)
fig.savefig(out/'overview.png',dpi=150);plt.close(fig)
for f in features:
    fig,ax=plt.subplots(figsize=(8,7),constrained_layout=True);draw(ax,f)
    fig.suptitle('待核验，不作为评分真值' if a.font else 'DRAFT ONLY / NOT SCORING GROUND TRUTH',fontsize=11,color='#a65d28')
    fig.savefig(out/(f['properties']['id']+'.png'),dpi=160);plt.close(fig)
text=['# 场景1目标区域核验','',
    '先看 overview.png，再放大 language_00 到 language_11 的图片。这12条意图分别用于两个起点，组成24个静态任务；动态任务复用其中8条。','',
    '**黄色是由源Mesh单独计算的候选语义区域，尚未经你核验，不是正确答案。灰色是物体水平投影，三角是起点。这里只画任务涉及的物体，不能据此推断所有空间都可通行。**','',
    '这次没有读取被测 RegionCompiler 的输出，也没有使用实验成功轨迹来修正标签。不过候选与算法使用同一套关系约定，因此单独实现不能代替人工判断。','',
    '请逐项确认：实体指得对不对；关系/参照系是否符合句意；黄色范围是否合理。你可以直接按编号回复“通过/修改”，并描述应增删的区域。也可在 review-decisions.csv 填写说明。默认 pending 不会被当作同意。','',
    '默认约定：附近为物体投影外0.75m内；两物体之间为最近表面连线两侧共0.5m宽；靠参照物的一端宽0.3m；世界前方为+X、右方为-Y。你若不同意这些约定，应先修改任务协议再评分，不能为了匹配预测而改答案。','',
    '黄色描述关系本身，之后还需独立检查机器人支撑、碰撞和连通；它不是已认证的停靠空间。正式评分会同时检查实际到达、楼层、正常完成及安全状态。','',
    'review-draft.geojson 保存可编辑多边形，支持常见GIS编辑器。确认后才把 provenance 设为 human_annotation、review_status 设为 approved，并填写 annotator/reviewed_at；导入器拒绝待核验标签。','']
for f in features:text.append(f'- {f["properties"]["id"]}：{f["properties"]["instruction"]}')
(out/'REVIEW.md').write_text('\n'.join(text),encoding='utf-8')
print(json.dumps({'regions':len(features),'review_status':'pending','output':str(out)},ensure_ascii=False))
