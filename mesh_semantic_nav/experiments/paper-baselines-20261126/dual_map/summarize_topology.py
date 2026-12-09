"""Export paired reference distances, keeping undefined geodesics empty, independent of policy outcomes."""
import csv
import json
from pathlib import Path
import statistics

def load(path):
    return json.loads(path.read_bytes())

def main():
    root=Path(__file__).resolve().parents[1]
    out=root/"dual_map/topology-diagnostics"
    scene="102344094";folder=out/scene
    groups=["published-main-v1","released-v025-v1","released-v024-v1","025-bed-render","024-bed-collider"]
    data={g:load(folder/(g+".json"))["variants"]["furniture"]["episodes"] for g in groups}
    deferrals=load(folder/"archived-view-v024.json")
    with (out/"102344094-paired.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["episode","category","archive_geodesic",*groups,"history_view_count","history_view_geodesic"])
        for i,r in sorted(data[groups[0]].items(),key=lambda p:int(p[0])):
            pts=deferrals[i]["candidates"]
            w.writerow([i,r["category"],r["archive"],*[data[g][i]["scorer"] for g in groups],len(pts),
                        pts[0]["geodesic"] if len(pts)==1 else None])
    diff={"current":[],"v024":[]}
    with (out/"frozen12-init-paired.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["key","archive","current_all_views","v024_all_views","v024_history_view_count","v024_history_view_geodesic"])
        for k in (root/"frozen/smoke-ids.txt").read_text().split():
            s,i=k.split("/");path=out/s
            pilot=load(root/"official-run/paired-v1/pilot/dual"/(k+".json"))
            old=load(path/"released-v024-v1.json")["variants"]["furniture"]["episodes"][i]
            hist=load(path/"archived-view-v024.json")[i]["candidates"]
            w.writerow([k,old["archive"],pilot["initial_geodesic"],old["scorer"],len(hist),hist[0]["geodesic"] if len(hist)==1 else None])
            diff["current"].append(abs(old["archive"]-pilot["initial_geodesic"]))
            diff["v024"].append(abs(old["archive"]-old["scorer"]))
    print({k:{"median_abs_m":statistics.median(xs),"max_abs_m":max(xs)} for k,xs in diff.items()})

if __name__=="__main__":main()
