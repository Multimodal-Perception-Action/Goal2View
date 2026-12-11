from collections import Counter
from math import dist
from statistics import median
from io_data import ROOT, targets, read_record, dump_csv, save, old_rows


def run():
    out=[]
    base=old_rows("hssd")
    for key in targets():
        a=read_record("hssd",key)["pools"]["dual"]["methods"]
        for name, r in a.items():
            acts=r["actions"]
            p=r["positions"]
            goal=r["endpoint"]
            assert r["success"]==int(base[key,name]["hit"])
            tail=next((i for i in range(len(p)-2,-1,-1) if dist(p[i],p[-1])>.001),-1)+1
            out.append(dict(key=key, method=name, steps=len(acts), hit=r["success"], reason=r["reason"],
                            final_ref=r["final"], goal_residual=dist(goal,p[-1]) if goal else None,
                            stationary_actions=len(acts)-tail, last20="".join(map(str,acts[-20:]))))
    dump_csv(ROOT/"quick-pairs.csv",out)
    for name in ("visibility","mapg"):
        sub=[r for r in out if r["method"]==name]
        print(name,"reason",Counter(r["reason"] for r in sub),
              "last20",Counter(r["last20"] for r in sub).most_common(4),
              "stationary>100",sum(r["stationary_actions"]>=100 for r in sub),
              "final_in_range",sum(r["final_ref"] is not None and r["final_ref"]<.1 for r in sub),
              "at_goal_10cm",sum(r["goal_residual"] is not None and r["goal_residual"]<.1 for r in sub),
              "residual_median",median(r["goal_residual"] for r in sub if r["goal_residual"] is not None))
    save(ROOT/"frozen-125.json",targets())

if __name__=="__main__":
    run()

