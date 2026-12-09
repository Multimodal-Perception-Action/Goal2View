"""Verify both official cohorts and export episode-level and matched comparisons."""
import csv
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    with gzip.open(path) as stream:
        return json.load(stream)


def write_csv(path, rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    vals=[v for v in values if v is not None and math.isfinite(v)]
    return statistics.mean(vals) if vals else None


def analyze(lane,phase):
    out=HERE/lane
    assert (out/(phase+'-passed.json')).is_file()
    rows=[]
    summaries=[]
    paired=[]
    for ds in ('hssd','mp3d'):
        manifest=json.loads((HERE.parent/'known-mesh-external-v1'/('freeze-'+ds+'.json')).read_bytes())
        groups=defaultdict(dict)
        for scene,ids in manifest[phase].items():
            for i in ids:
                key=scene+'/'+i
                row=load(out/'episodes'/ds/(key+'.json.gz'))
                assert row['key']==key
                if lane=='highest':
                    old=load(HERE.parent/'pool-planner-cross-v1/route/episodes'/ds/(key+'.json.gz'))
                    assert row['candidate_digest']==old['candidate_digest'] and row['count']==old['count']
                    tracks=row['methods']
                else:
                    tracks={method:row['tracks'][ident] for method,ident in row['trace_id'].items()}
                    assert set(tracks)==set(row['selected'])
                    for method,ix in row['selected'].items():
                        assert tracks[method]['goal']==(None if ix is None else row['points'][ix])
                for method,r in tracks.items():
                    initial=row['initial']
                    valid=initial is not None and math.isfinite(initial) and initial>0
                    if valid:
                        assert abs(r['spl']-r['success']*initial/max(initial,r['length_m']))<1e-4
                    assert r['success']==int(r['actions'][-1]==0 and r['final'] is not None and r['final']<.1)
                    ix=row.get('selected',{}).get(method)
                    line=dict(ds=ds,scene=scene,key=key,method=method,instance=row.get('instance'),
                              candidate_count=len(row['points']) if lane=='fixed' else row['count'],
                              digest=row.get('digest') or row.get('candidate_digest'),
                              eligible_any=int(bool(row['eligible'])) if lane=='fixed' else None,
                              index=ix,selected_eligible=int(ix in row['eligible']) if lane=='fixed' else None,
                              success=r['success'],spl=r['spl'] if valid else None,length_m=r['length_m'],
                              reason=r.get('reason'),actions=len(r['actions']),
                              matches_prior_actions=int(r['actions']==old['methods'][method]['actions']) if lane=='highest' else None)
                    rows.append(line)
                    groups[method][key]=line
        for method,episodes in groups.items():
            items=list(episodes.values())
            sr=mean(x['success'] for x in items)
            summaries.append(dict(dataset=ds,method=method,n=len(items),hits=sum(x['success'] for x in items),sr=sr,
                spl_n=sum(x['spl'] is not None for x in items),spl=mean(x['spl'] for x in items),
                eligible=sum(x['eligible_any'] for x in items) if lane=='fixed' else None,
                picked=sum(x['selected_eligible'] for x in items) if lane=='fixed' else None,
                same_actions=sum(x['matches_prior_actions'] for x in items) if lane=='highest' else None))
        ref='detour' if lane=='highest' else 'rerank_conditional'
        for method,records in groups.items():
            if method==ref:
                continue
            ours=groups[ref]
            assert ours.keys()==records.keys()
            same=[k for k in ours if ours[k]['success'] and records[k]['success']]
            paired.append(dict(dataset=ds,reference=ref,other=method,common=len(same),
                          reference_only=sum(ours[k]['success'] and not records[k]['success'] for k in ours),
                          other_only=sum(records[k]['success'] and not ours[k]['success'] for k in ours),
                          reference_length_m=mean(ours[k]['length_m'] for k in same),
                          other_length_m=mean(records[k]['length_m'] for k in same)))
    write_csv(out/(phase+'-episodes.csv'),rows)
    write_csv(out/(phase+'-summary.csv'),summaries)
    write_csv(out/(phase+'-paired.csv'),paired)
    (out/(phase+'-summary.json')).write_text(json.dumps(summaries,indent=2,allow_nan=False))
    print(json.dumps(summaries,allow_nan=False))


if __name__=='__main__':
    analyze(*sys.argv[1:])
