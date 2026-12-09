import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
E=Path('/storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126')
manifest={'tasks':{},'references':{},'source_manifests':{},'categories':{}}
for dataset,total,valid_count in [('hssd',1248,1217),('mp3d',2195,2195)]:
    p=E/'known-mesh-external-v1'/('freeze-'+dataset+'.json')
    source=json.loads(p.read_bytes());tasks=source['full']
    assert sum(map(len,tasks.values()))==total
    manifest['tasks'][dataset]=tasks
    manifest['source_manifests'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    categories=set();valid=0
    for scene,ids in tasks.items():
        for ep in ids:
            ref=E/'independent-category-nav-v1/episodes/partnr'/dataset/scene/(ep+'.json.gz')
            raw=ref.read_bytes();r=json.loads(gzip.decompress(raw))
            assert r['key']==scene+'/'+ep and r['dataset']==dataset
            categories.add(r['category']);valid+=r['initial'] is not None and r['initial']>0
            manifest['references'][dataset+'/'+scene+'/'+ep]={
                'category':r['category'],'start':r['positions'][0],'initial':r['initial'],
                'reference_path':str(ref),'reference_sha256':hashlib.sha256(raw).hexdigest()}
    assert valid==valid_count,(dataset,valid)
    manifest['categories'][dataset]=sorted(categories)
    print(dataset,'episodes',total,'valid_SPL',valid,'categories',sorted(categories),flush=True)
dest=ROOT/'full-manifest.json'
data=json.dumps(manifest,sort_keys=True,indent=2).encode()
if dest.exists():assert dest.read_bytes()==data
else:dest.write_bytes(data)
print('FULL_MANIFEST_FROZEN',hashlib.sha256(data).hexdigest(),flush=True)
