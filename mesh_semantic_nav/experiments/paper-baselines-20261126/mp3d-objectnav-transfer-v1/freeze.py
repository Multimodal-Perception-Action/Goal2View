"""Freeze the official MP3D ObjectNav validation split without looking at policy outcomes."""
from pathlib import Path
import gzip, hashlib, json, zipfile, collections
D=Path(__file__).resolve().parent
def digest(data): return hashlib.sha256(data).hexdigest()
def main():
    archive=D/'data/objectnav_mp3d_v1.zip'
    assets=json.loads(Path('/amax/lijingxuan/glmap-runtime/pointnav-ddppo-20261108/scene-assets-validation.json').read_bytes())['scenes']
    meshes={r['scene_id']:r['mesh'] for r in assets}
    all_ids={}; cats=collections.Counter()
    with zipfile.ZipFile(archive) as z:
        meta=json.loads(gzip.decompress(z.read('val/val.json.gz')))
        for name in sorted(n for n in z.namelist() if n.startswith('val/content/') and n.endswith('.json.gz')):
            scene=Path(name).name.split('.')[0]
            buf=z.read(name)
            path=D/'data'/name
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists(): path.write_bytes(buf)
            assert path.read_bytes()==buf
            doc=json.loads(gzip.decompress(buf))
            # ObjectNavDatasetV1.from_json enumerates records per scene. Raw IDs repeat.
            ids=[str(i) for i in range(len(doc['episodes']))]
            assert len(ids)==len(set(ids)) and Path(meshes[scene]).is_file()
            all_ids[scene]=ids
            cats.update(ep['object_category'] for ep in doc['episodes'])
        vocab=list(meta['category_to_task_category_id'])
        assert set(cats)<=set(vocab)
        scenery=sorted(all_ids,key=lambda s:digest(('mp3d-transfer-v1/'+s).encode()))
        pilot={s:sorted(all_ids[s],key=lambda i:digest(('pilot-v1/'+s+'/'+i).encode()))[:6] for s in scenery[:2]}
        freeze=dict(dataset='MP3D ObjectNav v1 val',archive_sha256=digest(archive.read_bytes()),categories=vocab,
                    scene_category_ids=meta.get('category_to_scene_annotation_category_id',meta.get('category_to_mp3d_category_id')),pilot=pilot,full=all_ids,
                    category_counts=cats,meshes={s:meshes[s] for s in all_ids})
    p=D/'frozen/freeze.json';p.parent.mkdir(exist_ok=True)
    b=json.dumps(freeze,sort_keys=True,indent=2).encode()
    if p.exists(): assert p.read_bytes()==b
    else:p.write_bytes(b)
    print(len(all_ids),sum(map(len,all_ids.values())),len(cats),pilot,digest(b),flush=True)
    print(freeze['scene_category_ids'],flush=True)
if __name__=='__main__': main()

