"""Independent manual polygon import. No predicted mask is accepted as gold."""
from pathlib import Path
import json
import shapely
from shapely.geometry import shape,mapping


def import_annotations(path,bundle,output):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('map_hash')!=bundle.fingerprint: raise ValueError('Annotations refer to a different map version')
    if not data.get('annotator') or not data.get('reviewed_at'): raise ValueError('Annotator/review timestamp missing')
    result=[]; ids=set()
    for feature in data['features']:
        props=feature['properties']; ident=props['id']
        if ident in ids: raise ValueError('Duplicate annotation ID')
        ids.add(ident); geom=shape(feature['geometry'])
        if geom.geom_type not in {'Polygon','MultiPolygon'} or not geom.is_valid or geom.area<=0: raise ValueError('Invalid ground polygon')
        if props.get('provenance') not in {'human_annotation','assistant_reviewed_geometry'}: raise ValueError('Reviewed annotation required')
        if props.get('review_status')!='approved':raise ValueError('Pending regions cannot be imported as ground truth')
        if props['floor'] not in {f.id for f in bundle.floors}: raise ValueError('Unknown floor')
        floor=next(f for f in bundle.floors if f.id==props['floor'])
        result.append({'id':ident,'floor':props['floor'],'provenance':props['provenance'],'geometry':mapping(geom),
            'review_status':'approved','reviewer':data['annotator'],'reviewed_at':data['reviewed_at'],
            'base_z':floor.z,'z_tolerance':.15,'map_hash':bundle.fingerprint})
    out={'map_hash':bundle.fingerprint,'annotator':data['annotator'],'reviewed_at':data['reviewed_at'],'regions':result}
    p=Path(output)
    if p.exists(): raise FileExistsError('Do not overwrite prior annotations')
    p.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); return out
