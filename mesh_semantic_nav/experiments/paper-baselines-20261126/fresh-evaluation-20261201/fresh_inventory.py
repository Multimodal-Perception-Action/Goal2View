import os,re,json,zipfile,gzip,hashlib,time
from pathlib import Path
ROOT=Path('/amax/zejian/dualstance-review-20261201/fresh-evaluation-20261201')
E=Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
PACK=E.parents[1]/'datasets/navigation-benchmarks-20261125/hssd/objectnav/objectnav_hssd-hab_v0.2.5.zip'
ROOT.mkdir(exist_ok=True)
salt='dualstance-post-freeze-unexposed-buildings-20261201-v1'
rank=lambda s:hashlib.sha256((salt+'/'+s).encode()).hexdigest()
with zipfile.ZipFile(PACK) as z:
 names=z.namelist()
 train={Path(n).name.split('.')[0] for n in names if n.startswith('train/content/') and n.endswith('.json.gz')}
 val={Path(n).name.split('.')[0] for n in names if n.startswith('val/content/') and n.endswith('.json.gz')}
allids=train|val
pat=re.compile(r'(?<![0-9])(?:'+ '|'.join(sorted(allids,key=len,reverse=True))+r')(?![0-9])')
seen={s:['official validation'] for s in val}
roots=[E.parent]+[Path('/amax/lijingxuan/glmap-runtime')/n for n in ['hssd-paired-20261126','dovsg-hssd-20261126','native-navigation-cohort-v1','hovsg-reproduction-20261110']]
skip={'.git','env','miniforge','conda-pkgs','conda-pkgs-clean','pip-cache','model-cache','wheels','site-packages','node_modules','src','sources','thirdparty','official','habitat-lab','MobileSAM','qa-gpt4scene-env','mp3d','third_party','ray-deps','deps','sim025','objects','incoming','git-metadata.git','data','datasets'}
errors=[]; n=0
for root in roots:
 for directory,dirs,files in os.walk(root,followlinks=False,onerror=lambda e:errors.append(str(e))):
  dirs[:]=[d for d in dirs if d not in skip]
  if Path(directory)==E.parent:
   dirs[:]=[d for d in dirs if not d.startswith(('mp3d-','between-','spatial-','semantic-region-','relation-','cgal-','shared-grid-'))]
  if Path(directory)==Path('/amax/lijingxuan/glmap-runtime'):
   dirs[:]=[d for d in dirs if not d.startswith(('route-','pointnav-','mp3d-','scene1-'))]
  for name in dirs+files:
   p=Path(directory)/name
   for s in pat.findall(str(p)):
    if len(seen.setdefault(s,[]))<8:seen[s].append(str(p))
  dirs[:]=[d for d in dirs if not pat.fullmatch(d) and not (len(d)==11 and d.isalnum() and any(c.isdigit() for c in d) and any(c.isalpha() for c in d))]
  for name in files:
   p=Path(directory)/name
   if p.suffix not in ('.json','.md','.log','.csv','.txt'):continue
   if pat.search(str(p)):continue
   try:
    if p.stat().st_size>2000000:continue
    for s in set(pat.findall(p.read_text(errors='replace'))):
     if len(seen.setdefault(s,[]))<8:seen[s].append(str(p))
    n+=1
   except OSError as ex:errors.append(str(ex))
  if n and n%10000==0:print('scanned',n,flush=True)
excluded={s.split('_')[0] for s in seen}
selected=[]
for s in sorted(train,key=rank):
 if s.split('_')[0] in excluded:continue
 selected.append(s);excluded.add(s.split('_')[0])
 if len(selected)==5:break
result={'salt':salt,'excluded_runtime_prefixes':['route-','pointnav-','mp3d-','scene1-'],'audit_roots':[str(p) for p in roots],'skip_directories':sorted(skip),'excluded_older_mp3d_relation_experiment_prefixes':['mp3d-','between-','spatial-','semantic-region-','relation-','cgal-','shared-grid-'],'skip_text_under_scene_named_path':True,'text_file_limit_bytes':2000000,'text_files_scanned':n,'read_errors':errors,'exposure_evidence':seen,'selected':selected,'scope':'No scene/building ID found in inspected HSSD-capable artifacts or runtime paths; older dedicated MP3D relation experiments and dependencies excluded. Not proof of no undocumented human exposure. HSSD train split, not official validation.'}
tasks={};entries=[];hashes={}
with zipfile.ZipFile(PACK) as z:
 for s in selected:
  raw=z.read('train/content/'+s+'.json.gz'); hashes[s]=hashlib.sha256(raw).hexdigest()
  eps=json.loads(gzip.decompress(raw))['episodes'];tasks[s]=[]
  for c in sorted({e['object_category'] for e in eps}):
   for ep in sorted([e for e in eps if e['object_category']==c],key=lambda e:rank(s+'/'+str(e['episode_id'])))[:5]:
    i=str(ep['episode_id']);tasks[s].append(i);entries.append({'scene':s,'episode':i,'category':c,'start':ep['start_position'],'rotation':ep['start_rotation']})
result.update(tasks=tasks,entries=entries,episode_sha256=hashes)
payload=json.dumps(result,indent=2,sort_keys=True)
with (ROOT/'fresh-frozen.json').open('x') as f:f.write(payload)
print(json.dumps({'train':len(train),'previously_exposed_ids':len(seen),'selected':selected,'tasks':{s:len(v) for s,v in tasks.items()},'errors':len(errors),'files_scanned':n,'manifest_sha256':hashlib.sha256(payload.encode()).hexdigest()},indent=2),flush=True)
