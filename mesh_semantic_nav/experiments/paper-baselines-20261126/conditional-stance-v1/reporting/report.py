"""Validate against immutable earlier scores, then render paired clinical-style readouts."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT.parent/"near-route-stance-v1"

def load(path):
    return json.loads(path.read_bytes())

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def run():
    data=rows(ROOT/"full-episodes.csv")
    full=load(ROOT/"full-summary.json")
    pilot=load(ROOT/"pilot-summary.json")
    co=load(PREV/"cohort.json")
    prev={(r["dataset"],r["key"]):r for r in rows(PREV/"full-episodes.csv")}
    current={(r["dataset"],r["key"]):r for r in data}
    assert len(current)==len(data)==3443 and set(current)==set(prev)
    for key,r in current.items():
        p=prev[key];support=p["old_support"];active=bool(support) and int(support)<=4
        src="new" if active else "old"
        assert r["digest"]==p["digest"] and (r["trigger"]=="True")==active
        assert r["cond_idx"]==p[src+"_idx"] and r["cond_hit"]==p[src+"_hit"]
        assert math.isclose(float(r["cond_length"]),float(p[src+"_length"]),abs_tol=.001)
        if p[src+"_spl"]:
            assert math.isclose(float(r["cond_spl"]),float(p[src+"_spl"]),abs_tol=.0001)
    assert all(pilot[k]==full[k] for k in ("mapg_only","ours_only","rescued28","retained16","diagnose"))
    lines=["# 原站位对偏移敏感时才重排","",
           "本轮唯一新增规则是使用原站位的八方向偏移通过数做判断。0–4 个方向通过时，执行原来的近路程站位重排。5–8 个方向通过时，直接保留最短路终点。没有原终点的任务沿用空候选处理。规则在专项执行前冻结，两个数据集共用。八方向偏移量为半个前进步长，每个方向均检查可通行性、目标足迹近邻关系及可见性。",
           "", "## MP3D 专项","",
           f"- 旧版仅 MAPG 成功的 52 条，条件版成功 {full['mapg_only']['cond']['hits']} 条。逐任务核对，每次重排版此前追回的 28 条中，条件版保住 {full['rescued28']['cond']['hits']} 条。",
           f"- 旧版仅原最短路成功的 17 条，条件版成功 {full['ours_only']['cond']['hits']} 条；此前每次重排保住的 16 条里，本轮保住 {full['retained16']['cond']['hits']} 条。",
           "", "## 完整验证集","",
           "| 数据集 | 版本 | 成功数 | SR | SPL | 三方共同成功时的平均实际路程 |","|---|---|---:|---:|---:|---:|"]
    for ds in ("hssd","mp3d"):
        s=full[ds]
        for m,label in (("short","原最短路"),("always","每次重排"),("cond","条件重排")):
            a=s[m]
            lines.append(f"| {ds.upper()} | {label} | {a['hits']}/{s['n']} | {a['sr']:.2%} | {a['spl']:.4f} | {s['common'][m]:.4f} m |")
    lines+=["","SR 分母为全部任务。SPL 沿用原评分有效分母，HSSD 为 1,217，MP3D 为 2,195。路程按连续执行位置累计，三行使用完全相同的成功任务。"]
    for ds in ("hssd","mp3d"):
        s=full[ds];c=s["common"];q=s["always_pair"];b=s["short_pair"]
        saving=c["always"]-c["cond"];gap=c["cond"]-c["short"]
        common=[r for r in data if r["dataset"]==ds and all(r[m+"_hit"]=="1" for m in ("short","always","cond"))]
        assert len(common)==c["n"]
        diff=[float(r["cond_length"])-float(r["always_length"]) for r in common]
        shorter=sum(x<-.001 for x in diff);longer=sum(x>.001 for x in diff)
        lines+=["",f"### {ds.upper()}","",
                f"- 原终点存在 {s['n']-s['empty']} 条。条件版触发 {s['triggers']} 条，实际改变终点 {s['changed']} 条；每次重排版改变 {s['always_changed']} 条。",
                f"- 相较每次重排，新增成功 {q['gain']} 条、失去 {q['loss']} 条。相较原最短路，新增 {b['gain']} 条、失去 {b['loss']} 条。",
                f"- 三方都成功的 {c['n']} 条中，条件版相对每次重排平均少走 {saving:.4f} m，相对原最短路平均多走 {gap:.4f} m。相较每次重排，缩短超过 1 mm 的有 {shorter} 条，增加超过 1 mm 的有 {longer} 条，其余变化在 1 mm 内。"]
    lines+=["","候选、实例、起点、控制器、循环停车规则和 500 步上限全部沿用冻结设置。条件版在 Habitat 对两套全集实际执行，另两组复用冻结的逐任务记录。所有条件版轨迹均逐步核对了所选分支的动作、位置和原评分。本专项包含在 MP3D 全量中。"]
    (ROOT/"条件重排全量报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    focused=[]
    for name in ("mapg_only","ours_only"):
        for k in co[name]:
            r=current["mp3d",k]
            focused.append(dict(cohort=name,**r))
    with (ROOT/"专项69条逐任务核对.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,focused[0].keys());writer.writeheader();writer.writerows(focused)
    print("audited all",len(data),"episodes and",len(focused),"focused outcomes")

if __name__=="__main__":run()

