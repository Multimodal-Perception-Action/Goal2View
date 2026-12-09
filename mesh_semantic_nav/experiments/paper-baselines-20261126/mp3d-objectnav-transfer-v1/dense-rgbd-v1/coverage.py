import csv,json
from pathlib import Path
from layout import *
OUT=HERE/'results'
def save(name,rows):
    tmp=OUT/(name+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    tmp.replace(OUT/name)
def collect():
    OUT.mkdir(exist_ok=True);rows=[];floors=[];inputs=[];hexes=[]
    import hashlib
    for s in SCENES:
        folder=WORK/'frames'/s;r=json.loads((folder/'coverage.json').read_bytes())
        assert r['navmesh']['reference_cells']==r['navmesh']['covered']
        assert r['dense_surface']['by_level'].keys()==r['sparse_surface']['by_level'].keys()
        rows.append(dict(scene=s,positions=r['stations'],frames=r['frames'],annotated_levels=r['levels'],sampled_levels=len(r['dense_surface']['by_level']),
             represented_islands=len(r['navmesh']['islands']),reference_cells=r['navmesh']['reference_cells'],reference_cells_covered=r['navmesh']['covered'],
             sparse_surface_hits=r['sparse_surface']['hits'],dense_surface_hits=r['dense_surface']['hits'],audit_surface_cells=r['dense_surface']['tested'],
             sparse_observed_instances=r['sparse']['instances'],dense_observed_instances=r['dense']['instances'],all_goal_instances=r['dense']['total_instances'],
             sparse_observed_classes=len(r['sparse']['categories']),dense_observed_classes=len(r['dense']['categories']),all_goal_classes=len(r['dense']['total_categories'])))
        assert r['sparse_surface']['tested']==r['dense_surface']['tested']
        for key in r['dense_surface']['by_level']:
            a=r['sparse_surface']['by_level'][key];b=r['dense_surface']['by_level'][key]
            floors.append(dict(scene=s,height_bin=key,approx_level_floor_height=r['level_z'][int(key)],independent_poses=b['probe_views'],
                    sparse_surface_hits=a['hits'],dense_surface_hits=b['hits'],test_surface_cells=b['surface_cells']))
        meta=json.loads((folder/'manifest.json').read_bytes())
        sparse=json.loads((PREVIOUS/'aligned-v2/frames'/s/'manifest.json').read_bytes())
        assert [x['sha256'] for x in meta['frames'][:16]]==[x['sha256'] for x in sparse['frames']]
        inputs.append(dict(scene=s,manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest(),frames=len(meta['frames'])))
    save('coverage.csv',rows);save('coverage-by-floor.csv',floors);save('inputs.csv',inputs)
    return rows
if __name__=='__main__':print(collect(),flush=True)

