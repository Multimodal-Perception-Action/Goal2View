"""Fixed task specifications. Feasibility must be measured with each real robot."""
from pathlib import Path
import itertools
import json

root=Path(__file__).resolve().parents[1]
starts=[[-1.65,-1.55,0.,.01],[1.55,-1.55,3.14159265,.01],[1.65,.65,3.14159265,.01]]
targets=[[-1.55,-1.45],[.0,-1.8],[1.55,-1.45],[1.55,.5]]
coordinate_starts=starts+[[1.5,-.6,1.57,.01],[-1.55,-.65,-1.57,.01],[.1,-1.6,0.,.01]]
tasks=[]
for i,(start,target) in enumerate(itertools.product(coordinate_starts,targets)):
    tasks.append({'id':f'coordinate_{i:02d}','class':'static_coordinate','start':start,'goal':target,'feasibility_verified':False})
expressions=[
 ('去茶桌附近',{'op':'near','anchors':['tea_table']}),
 ('去展示柜附近',{'op':'near','anchors':['display_cabinet']}),
 ('去门附近',{'op':'near','anchors':['door_leaf']}),
 ('去第一把客椅附近',{'op':'near','anchors':['guest_chair_1']}),
 ('去第二把客椅附近',{'op':'near','anchors':['guest_chair_2']}),
 ('去第三把客椅附近',{'op':'near','anchors':['guest_chair_3']}),
 ('去垃圾桶附近',{'op':'near','anchors':['waste_bin']}),
 ('去水桶附近',{'op':'near','anchors':['water_container']}),
 ('去世界坐标正X方向的茶桌一侧',{'op':'front','anchors':['tea_table'],'frame':'world'}),
 ('去世界坐标负Y方向的茶桌一侧',{'op':'right','anchors':['tea_table'],'frame':'world'}),
 ('去茶桌靠门的一端',{'op':'end_near','anchors':['tea_table','door_leaf']}),
 ('去第一把客椅和展示柜之间',{'op':'between','anchors':['guest_chair_1','display_cabinet']})]
for i,(text,expr) in enumerate(expressions):
    for j,start in enumerate(starts):
        tasks.append({'id':f'language_{i:02d}_{j}','class':'static_language','start':start,'instruction':text,
            'gold_intent':{'status':'resolved','expression':expr},'feasibility_verified':False,
            'region_annotation_status':'requires_independent_region_annotation'})
for i,(text,expected) in enumerate([('去二楼前台附近','entity_not_found'),('去电梯口','entity_not_found'),
    ('去椅子附近','needs_clarification'),('去茶桌前面','needs_clarification'),('去咖啡机附近','entity_not_found'),
    ('去它旁边','needs_clarification')]):
    tasks.append({'id':f'negative_{i}','class':'negative_language','instruction':text,'expected':expected,'start':starts[0],
                  'feasibility_verified':False})
payload={'schema':1,'source_scene':'scene1_frame220','task_counts':{'coordinate':24,'positive_language':36,'negative_language':6},
         'status':'fixed_specifications_not_yet_physical_feasibility_certified','tasks':tasks}
path=root/'configs/scene1_tasks.json'; path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
print(path)
