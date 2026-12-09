"""Compare archived successful paths, conditioning descriptively on actual STOP separation."""
import json
import math
import statistics
from collections import defaultdict
from audit import OUT, paths, load_table, write_csv


def main():
    rows=[]
    bins=defaultdict(list)
    for r in load_table():
        if float(r["dual_SR"])!=1 or float(r["hovsg_SR"])!=1:continue
        a,b=[json.loads(p.read_bytes()) for p in paths(r["key"]).values()]
        s=a["positions"][0]
        stop_gap=math.dist(a["positions"][-1],b["positions"][-1])
        diff=b["length_m"]-a["length_m"]
        row=dict(key=r["key"],stop_euclidean_gap_m=stop_gap,dual_length_m=a["length_m"],hov_length_m=b["length_m"],
            hov_minus_dual_m=diff,dual_start_stop_euclidean_m=math.dist(s,a["positions"][-1]),
            hov_start_stop_euclidean_m=math.dist(s,b["positions"][-1]))
        for k,x in zip(["dual","hov"],(a,b)):
            observed=sum(math.dist(p,q) for p,q in zip(x["positions"],x["positions"][1:]))
            assert abs(observed-x["length_m"])<.002
            assert abs(x["spl"]-x["initial_geodesic"]/max(x["initial_geodesic"],observed))<1e-4
        rows.append(row)
        label="le_10cm" if stop_gap<=.1 else "above_10cm"
        bins[label].append(diff)
        if stop_gap<=.01:bins["within_1cm"].append(diff)
    assert len(rows)==808
    write_csv("common_stop_separation.csv",rows)
    result={k:dict(n=len(v),sum_gap=sum(v),mean_gap=statistics.mean(v),median_gap=statistics.median(v),
        dual_shorter=sum(x>.01 for x in v),hov_shorter=sum(x<-.01 for x in v)) for k,v in bins.items()}
    result["median_stop_separation_m"]=statistics.median(r["stop_euclidean_gap_m"] for r in rows)
    (OUT/"common_stop_summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
