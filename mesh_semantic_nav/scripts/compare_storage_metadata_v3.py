"""Compare fixed-task v2/v3 outcomes and audit actual topology loss."""
import argparse, ast, hashlib, json, zlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.ndimage import label
from mesh_semantic_nav.compression import decode


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();root=Path(args.root);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    oldsrc=root/'source-semantic-pilot-20261113-v2';newsrc=root/'source-semantic-storage-20261113-v3'
    unchanged={}
    for relative in ['src/mesh_semantic_nav/compression.py','src/mesh_semantic_nav/regions.py','src/mesh_semantic_nav/planning.py']:
        assert sha(oldsrc/relative)==sha(newsrc/relative),relative
        unchanged[relative]=sha(newsrc/relative)
    def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    oldfunc=functions(oldsrc/'src/mesh_semantic_nav/storage_baselines.py');newfunc=functions(newsrc/'src/mesh_semantic_nav/storage_baselines.py')
    assert all(newfunc.get(k)==v for k,v in oldfunc.items())
    assert set(newfunc)-set(oldfunc)=={'navigation_metadata'}
    result={'source_unchanged':unchanged,'all_existing_priority_functions_ast_identical':True,
            'new_function':'navigation_metadata','api_calls':0,'physics_tasks':0,'scenes':{}}
    for scene in ['scene1','scene2','scene3']:
        old=root/f'artifacts/semantic-storage-{scene}-v2-20261113';new=root/f'artifacts/semantic-storage-{scene}-v3-20261113'
        status=json.loads((new/'status.json').read_text());assert status['failure'] is None and status['state']=='finished'
        a=json.loads((old/'results.json').read_text());b=json.loads((new/'results.json').read_text())
        ai=json.loads((old/'inputs.json').read_text());bi=json.loads((new/'inputs.json').read_text())
        assert bi['metadata_mode']=='navigation'
        for key in ['bundle_hash','tasks_sha256','profile_sha256','floor','resolution','resolved_intents','negative_or_ambiguous']:
            assert ai[key]==bi[key],(scene,key)
        equal_files={name:sha(old/name)==sha(new/name) for name in ['observed-events.json','policy-queries.json']}
        assert all(equal_files.values()),(scene,equal_files)
        ap=json.loads((old/'static-priorities.json').read_text());bp=json.loads((new/'static-priorities.json').read_text())
        for key in ['route','detour']:assert ap['route'][key]==bp['route'][key]
        for key in ['primary','secondary','primary_tiles','secondary_tiles']:assert ap['connectivity'][key]==bp['connectivity'][key]
        _,free=decode((new/'policies/geometry-1.bin').read_bytes());truth,ntruth=label(free)
        detail=[]
        for config in b['compressions']:
            c=dict(config);ratio=config['ratio'];method=config['strategy'];path=new/f'policies/{method}-{ratio:g}.bin'
            if path.exists():
                data=path.read_bytes();_,actual=decode(data);payload=json.loads(zlib.decompress(data[4:]));tile=payload['tile']
                labels,ncomp=label(actual);assert not (actual&~free).any()
                spans=[np.unique(labels[truth==i]) for i in range(1,ntruth+1)]
                nsplit=sum(sum(z!=0)>1 for z in spans);removed=sum(not (z!=0).any() for z in spans)
                mixed=0;retained=0;selected={(r//tile,c//tile) for r,c,*_ in payload['details']}
                for r in range(0,free.shape[0],tile):
                    for col in range(0,free.shape[1],tile):
                        block=free[r:r+tile,col:col+tile]
                        if block.any() and not block.all():
                            mixed+=1;retained+=int((r//tile,col//tile) in selected)
                c['topology']={'original_free_cells':int(free.sum()),'retained_free_cells':int(actual.sum()),
                    'lost_free_cells':int((free&~actual).sum()),'false_free_cells':int((actual&~free).sum()),
                    'original_components_4':ntruth,'compressed_components_4':ncomp,
                    'original_components_split':int(nsplit),'original_components_removed':int(removed),
                    'mixed_tiles':mixed,'retained_mixed_tiles':retained,
                    'exact_free_grid':bool(np.array_equal(free,actual))}
            detail.append(c)
        stats={version:{'row_status_counts':dict(Counter(x['status'] for x in data['rows'])),
                        'summary':data['summary'],'full_bytes':data['compressions'][0]['full_bytes']}
               for version,data in [('v2',a),('v3',b)]}
        result['scenes'][scene]={'fixed_inputs_unchanged':equal_files,
            'event_sha256':sha(new/'observed-events.json'),'queries_sha256':sha(new/'policy-queries.json'),
            'priority_lists_unchanged':True,'status':status,'versions':stats,'v3_configurations':detail}
    (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'scenes':{s:{'bytes_v2':v['versions']['v2']['full_bytes'],
        'bytes_v3':v['versions']['v3']['full_bytes'],'row_status':v['versions']['v3']['row_status_counts'],
        'topology_changed_policies':sum(not c['topology']['exact_free_grid'] for c in v['v3_configurations'] if 'topology' in c)}
        for s,v in result['scenes'].items()}}))


if __name__=='__main__':main()
