"""Summarize audited per-task outcomes without accessing the simulator."""
import collections
import csv
import io
import sys
from common import DATASETS, ROOT, POOLS, SCORES, atomic


def write_csv(path, records):
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(records[0]))
    writer.writeheader();writer.writerows(records)
    atomic(path,stream.getvalue().encode("utf-8"))


def report(lane,phase,folder=None):
    folder = folder or ROOT/lane/"readout"
    summary, pairs = [], []
    for ds in DATASETS:
        path=folder/(ds+"-"+phase+".csv")
        with path.open() as f:
            rows=list(csv.DictReader(f))
        groups=collections.defaultdict(dict)
        for r in rows:
            groups[r["group"]][r["key"]]=r
        keys=set(next(iter(groups.values())))
        assert all(set(g)==keys for g in groups.values())
        for method,g in groups.items():
            hit=sum(int(r["hit"]) for r in g.values())
            spl=[float(r["spl"]) for r in g.values() if r["spl"]]
            row=dict(dataset=ds,method=method,tasks=len(keys),hits=hit,sr=hit/len(keys),spl_n=len(spl),spl=sum(spl)/len(spl))
            if lane=="pools":
                assert all(len({x[k]["candidates"] for x in groups.values()})==1 for k in keys)
                pool=method.split("/")[0]
                assert all(len({groups[pool+"/"+m][k]["digest"] for m in SCORES})==1 for k in keys)
                row.update(nonempty_raw=sum(int(r["raw"])>0 for r in g.values()),
                    nonempty_matched=sum(int(r["candidates"])>0 for r in g.values()),
                    candidate_has_official=sum(int(r["available"]) for r in g.values()),
                    selected_official=sum(int(r["selected"]) for r in g.values()),
                    selected_and_success=sum(int(r["selected"]) and int(r["hit"]) for r in g.values()),
                    selected_but_failed=sum(int(r["selected"]) and not int(r["hit"]) for r in g.values()),
                    missed_selection_but_succeeded=sum(not int(r["selected"]) and int(r["hit"]) for r in g.values()))
            summary.append(row)
        comparisons=[("detour","hov")] if lane=="route" else (
            [(p+"/mapg",p+"/visibility") for p in POOLS]
            +[(a+"/"+m,b+"/"+m) for a,b in (("wide","geometry"),("geometry","dual"),("wide","dual")) for m in SCORES])
        for a,b in comparisons:
            for scene in ["ALL"]+sorted({k.split("/")[0] for k in keys}):
                subset=keys if scene=="ALL" else {k for k in keys if k.split("/")[0]==scene}
                c=collections.Counter((int(groups[a][k]["hit"]),int(groups[b][k]["hit"])) for k in subset)
                pairs.append(dict(dataset=ds,scene=scene,first=a,second=b,n=len(subset),both=c[1,1],first_only=c[1,0],
                                  second_only=c[0,1],neither=c[0,0],net_second=c[0,1]-c[1,0]))
    write_csv(folder/(phase+"-metrics.csv"),summary)
    write_csv(folder/(phase+"-paired.csv"),pairs)


if __name__=="__main__":
    report(*sys.argv[1:])

