"""Make a cross-lane report from the verified, complete records on 106."""
import csv
import json
import statistics as stats
from pathlib import Path
ROOT=Path(__file__).resolve().parent
E=ROOT.parent
cat=E/"known-category-factor-v1/readout"
fixed=E/"fixed-completion-v1"
ext=E/"external-expert-stance-v1/readout"
def read(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def tbl(cols,data):
    return ["| "+" | ".join(map(str,r))+" |" for r in [cols,["---"]*len(cols),*data]]
def pct(a,n):return f"{100*a/n:.2f}%"
def perf(a,n,spl):return f"{a}/{n} · {pct(a,n)} · {spl:.4f}"
def validate(n,ds):assert n==dict(hssd=1248,mp3d=2195)[ds]
def main():
    report=["# 已知标注 Mesh 导航的公平对照","",
            "HSSD 使用 1,248 条 ObjectNav 任务，MP3D 使用 2,195 条。SR 按全部任务计算。表中同时给出成功数、SR 和 SPL。固定实例只约束策略；官方 STOP 评分允许同类别任一合格视点。",""]
    cats={d:read(cat/(d+"-full.json")) for d in ("hssd","mp3d")}
    summaries=rows(fixed/"full-summary.csv")
    fixed_map={(r["dataset"],r["group"]):r for r in summaries}
    assert len(fixed_map)==18
    hz=[(d,m) for d in ("hssd","mp3d") for m in ("partnr","mteqa","mteqa224","visibility")]
    exs={(d,m):read(ext/f"{d}-{m}-full-canonical.json") for d,m in hz}
    report+=["## 所有同类别实例可选，停靠区与停车复核交叉对照","",
             "各组共用 Mesh、实例、多高度 NavMesh、Detour、执行器和动作预算。每个实例最多 32 个候选，每个类别在起点连通分量最多 256 个，各自产生候选。D 在这个上限下重新运行。",""]
    names={"A":"A · Habitat 无遮挡站位","B":"B · Habitat 无遮挡站位＋停车复核","C":"C · 双图停靠区","D":"D · 双图停靠区＋停车复核"}
    rt=[]
    for k,name in names.items():
        r=[name]
        for d in cats:
            z=cats[d][k];validate(z["n"],d)
            r.append(perf(z["hits"],z["n"],z["spl"]))
        rt.append(r)
    report+=tbl(["方法","HSSD","MP3D"],rt)+[""]
    report+=tbl(["D 相对 B","仅 D 成功","仅 B 成功","共同成功","共同成功平均路程 B / D（米）","SR 配对差 95% 区间（百分点）","SPL 配对差 95% 区间"],
                [[d.upper(),z["only_D"],z["only_B"],z["common"],f'{z["path_B"]:.2f} / {z["path_D"]:.2f}'," ~ ".join(f"{v*100:.2f}" for v in z["delta_SR_ci"])," ~ ".join(f"{v:.4f}" for v in z["delta_SPL_ci"])] for d,c in cats.items() for z in [c["B_D"]]])+[""]
    report+=["HSSD 有 4 条冻结任务的起点不属于任何 NavMesh 连通分量。两种候选生成器均无可达候选，四组均计为失败。Habitat 默认把分量 −1 当成任意岛，适配器对此使用同一可达性约束。HSSD 的 42 个场景 ID 对应 41 个基础建筑 ID。","",
             "## 固定一个实例，候选生成与选点","",
             "6 米宽区按原始四方法运行代码重建，逐条核对历史选点及已存的配平候选摘要。近物区和双图区沿用冻结的候选配平协议。每组使用同一版停车执行。候选、选中、STOP 均按官方类别级视点评价。离散动作后的实际停车位置可偏离选点。",""]
    labels={"wide/ok_robot":"原 6 米／OK-Robot 站位","wide/bim_view":"原 6 米／BIM 巡检视点重实现","wide/mapg":"原 6 米／MAPG","wide/visibility":"原 6 米／原可见最短路","wide/conditional":"原 6 米／冻结的条件重排","geometry/mapg":"几何近物区／MAPG","geometry/visibility":"几何近物区／原可见最短路","dual/mapg":"双图停靠区／MAPG","dual/visibility":"双图停靠区／原可见最短路"}
    data=[]
    for m,l in labels.items():
        row=[l]
        for d in cats:
            z=fixed_map[(d,m)];n=int(z["n"]);validate(n,d)
            row+=[" / ".join(z[k] for k in ("available","selected","success")),f'{pct(int(z["success"]),n)} / {float(z["SPL"]):.4f}']
        data.append(row)
    report+=tbl(["方法","HSSD 含合格点／选中／停对","HSSD SR / SPL","MP3D 含合格点／选中／停对","MP3D SR / SPL"], data)+[""]
    report+=["## 增补的外部作者模块","",
             "PARTNR 使用全观测 Furniture 分支的站位选择。MT-EQA 用作者最佳视点 IoU，在语义三角网上计算中心区域可见目标掩码，主运行用 64×64、12 个朝向。可见最短路行与 MT-EQA 共用候选。两个作者模块均接入共同的 ObjectNav 执行器。",""]
    exp=[]
    for m,l in [("partnr","PARTNR 站位适配"),("mteqa224","MT-EQA 最佳视点适配（224×224）"),("mteqa","MT-EQA 分辨率对照（64×64）"),("visibility","同 MT-EQA 候选的可见最短路")]:
        row=[l]
        for d in cats:
            z=exs[d,m];validate(z["episodes"],d)
            assert z["historical_spl_keys_matched"]
            phases=f'{z["candidate_has_qualified"]} / {z["selected_qualified"]} / {z["hits"]}'
            row+=[phases,perf(z["hits"],z["episodes"],z["spl"]),z["spl_denominator"]]
        exp.append(row)
    report+=tbl(["方法","HSSD 有点／选中／停对","HSSD","SPL 分母","MP3D 有点／选中／停对","MP3D","SPL 分母"],exp)+[""]
    blind=rows(ROOT/"paired.csv"); f=read(ROOT/"holdout-frozen.json")["tasks"]
    assert {(r["scene"],r["task"]) for r in blind}=={(s,i) for s,ids in f.items() for i in ids}
    report+=["## 新建筑盲测","",
             "任务选自 HSSD 官方 train 包。按建筑标识排除项目已用的 42 个验证场景和 2 个既有留出场景，同一基础建筑的变体一并排除。查看成绩前固定 3 栋建筑，按类别最多抽 4 条，共 64 条。三栋逐栋列出以呈现不确定性。",""]
    data=[]
    for sc in list(f)+["合计"]:
        group=blind if sc=="合计" else [r for r in blind if r["scene"]==sc]
        row=[sc,len(group)]
        for m in ("B","D"):
            hits=sum(int(r[m+"_hit"]) for r in group)
            vals=[float(r[m+"_spl"]) for r in group if r[m+"_spl"]]
            row.append(perf(hits,len(group),stats.mean(vals)) if vals else str(hits))
        row.extend(sum(int(r[k+"_hit"]) and not int(r[n+"_hit"]) for r in group) for k,n in (("B","D"),("D","B")))
        data.append(row)
    report+=tbl(["建筑","任务","B","D","仅 B","仅 D"],data)+["","对照目录含冻结代码、选点与动作日志、逐任务原评分、分场景配对统计。原来无候选上限的完整系统，以及 HOV-SG / Detour 的既有对照，保留在各自原目录。"]
    (ROOT/"整轮实验汇总.md").write_text("\n".join(report)+"\n",encoding="utf-8")
if __name__=="__main__":main()

