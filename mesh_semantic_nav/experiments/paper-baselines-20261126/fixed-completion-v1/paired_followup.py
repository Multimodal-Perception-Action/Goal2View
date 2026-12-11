"""Independent post-run accounting including old STOP vs new STOP and scene bootstrap."""
import csv
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(name, rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
def summarize(a,b):
    scenes=sorted({r["scene"] for r in a.values()})
    assert set(a)==set(b)
    def stats(keys):
        ordered=[(a[k],b[k]) for k in keys]
        for x,y in ordered:
            assert x["instance"]==y["instance"] and x["scene"]==y["scene"]
            assert bool(x["spl"])==bool(y["spl"])
        delta=[float(y["spl"])-float(x["spl"]) for x,y in ordered if x["spl"]]
        shared=[(float(x["length_m"]),float(y["length_m"])) for x,y in ordered if int(x["hit"]) and int(y["hit"])]
        gain=sum(int(y["hit"])>int(x["hit"]) for x,y in ordered)
        loss=sum(int(y["hit"])<int(x["hit"]) for x,y in ordered)
        return [len(ordered),gain,loss,len(delta),sum(delta),len(shared),
                sum(x for x,y in shared),sum(y for x,y in shared)]
    bins=np.asarray([stats([k for k,r in a.items() if r["scene"]==s]) for s in scenes])
    tot=bins.sum(0)
    boot=bins[np.random.default_rng(271127).integers(len(bins),size=(10000,len(bins)))].sum(1)
    def intervals(col):
        values=col[np.isfinite(col)];return np.percentile(values,[2.5,97.5])
    dsr=(boot[:,1]-boot[:,2])/boot[:,0]
    dspl=np.divide(boot[:,4],boot[:,3],out=np.full(len(boot),np.nan),where=boot[:,3]>0)
    dlen=np.divide(boot[:,7]-boot[:,6],boot[:,5],out=np.full(len(boot),np.nan),where=boot[:,5]>0)
    return dict(n=int(tot[0]),gain=int(tot[1]),loss=int(tot[2]),SR_diff=(tot[1]-tot[2])/tot[0],
                SR_low=intervals(dsr)[0],SR_high=intervals(dsr)[1],SPL_n=int(tot[3]),SPL_diff=tot[4]/tot[3],
                SPL_low=intervals(dspl)[0],SPL_high=intervals(dspl)[1],common_n=int(tot[5]),
                common_a_m=tot[6]/tot[5],common_b_m=tot[7]/tot[5],
                length_diff_low=intervals(dlen)[0],length_diff_high=intervals(dlen)[1])

def main():
    old=read(ROOT.parent/"known-mesh-external-v1/readout/by-episode.csv")
    new=read(ROOT/"full-episodes.csv")
    groups=defaultdict(dict)
    for r in new:groups[r["dataset"],r["group"]][r["key"]]=r
    for r in old:
        for label,m in (("mapg","mapg_near"),("visibility","dual_view"),("bim_view","bim_view"),("ok_robot","ok_robot")):
            groups[r["dataset"],"old/"+label][r["key"]]=dict(scene=r["scene"],instance=r["instance"],hit=r[m+"_success"],
                spl=r[m+"_spl"] if r["initial"] and float(r["initial"])>0 else "",length_m=r[m+"_length_m"])
    compares=[("old/"+m,"wide/"+m) for m in ("mapg","visibility","bim_view","ok_robot")]
    compares+=[("wide/visibility","wide/conditional"),("wide/mapg","wide/conditional"),
               ("geometry/mapg","dual/mapg"),("geometry/visibility","dual/visibility"),
               ("geometry/mapg","geometry/visibility"),("dual/mapg","dual/visibility")]
    intervals=[]
    for ds in ("hssd","mp3d"):
        for a,b in compares:
            intervals.append(dict(dataset=ds,A=a,B=b,**summarize(groups[ds,a],groups[ds,b])))
    write("paired-intervals.csv",intervals)
    summary=read(ROOT/"full-summary.csv")
    labels={"wide/ok_robot":"原 6 米 · OK-Robot","wide/bim_view":"原 6 米 · BIM","wide/mapg":"原 6 米 · MAPG","wide/visibility":"原 6 米 · 可见选点","wide/conditional":"原 6 米 · 条件重排","geometry/mapg":"几何近物 · MAPG","geometry/visibility":"几何近物 · 可见选点","dual/mapg":"双图停靠 · MAPG","dual/visibility":"双图停靠 · 可见选点"}
    lines=["# 固定实例全量补充对照","","HSSD 和 MP3D 分别先跑冻结的 12 条，再覆盖 1,248 和 2,195 条。九组共享冻结实例、起点、500 步及修复循环的停车执行器。每次实际 STOP 后按 Habitat 的原视点评分。宽候选使用原 6 米四方法表对应集合；另外四组使用原配平近物和双图候选。两种协议分组解释。","",
      "原四方法表历史只留存候选数和选中坐标。这里按冻结的原版算法、Mesh、实例与随机种子重建候选，核对四个原终点均一致，并重现后来独立归档的配平子集及坐标哈希。整组候选哈希从本轮开始归档。改进选点预先指定为原站位敏感时重排，沿用八方向半步检查；只在相近路程候选中换点。","",
      "| 数据集 | 组别 | 候选有合格点 | 选中合格点 | 实际停对/任务数 | SR | SPL |","|---|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['dataset'].upper()} | {labels[r['group']]} | {r['available']} | {r['selected']} | {r['success']}/{r['n']} | {float(r['SR']):.2%} | {float(r['SPL']):.4f} |")
    lines+=["","三阶段采用同一组官方类别视点。第一列检查候选中是否存在合格位置，第二列检查所选终点，第三列按机器人实际发出 STOP 的位置判分。给定的实例 ID 限制候选生成与选点。评分接受类别下任一实例的合格视点，因此可能在邻近的另一同类物体旁得分。三步计数没有提供指定实例身份核验。","",
      "双图组复用并核验同候选哈希、同起点、同终点、同执行器的既有轨迹。同任务下相同终点共享同一条确定性轨迹。每组逐任务来源已保存。","",
      "## 同一打分器更换目标区域","","| 数据集 | 打分器 | 几何近物→双图新增成功 | 损失成功 | 净增加 | SR 差及场景配对 95% 区间（百分点）| SPL 差 | 共同成功实际路程（米） |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in intervals:
        if r["A"].startswith("geometry/") and r["B"].startswith("dual/"):
            method="MAPG" if r["A"].endswith("mapg") else "可见选点"
            lines.append(f"| {r['dataset'].upper()} | {method} | {r['gain']} | {r['loss']} | {r['gain']-r['loss']:+d} | {100*r['SR_diff']:+.2f} [{100*r['SR_low']:+.2f}, {100*r['SR_high']:+.2f}] | {r['SPL_diff']:+.4f} | {r['common_a_m']:.2f} → {r['common_b_m']:.2f}（{r['common_n']} 条） |")
    nsc={"hssd":len({r["scene"] for r in new if r["dataset"]=="hssd"}),"mp3d":len({r["scene"] for r in new if r["dataset"]=="mp3d"})}
    lines+=["",f"逐任务、逐场景及配对区间见 full-episodes.csv、full-scenes.csv 和 paired-intervals.csv。SR 覆盖全集，SPL 在 HSSD 取 1,217 条有效距离任务，在 MP3D 取 2,195 条。HSSD 覆盖 {nsc['hssd']} 个场景，MP3D 覆盖 {nsc['mp3d']} 个场景。区间按场景重采样 10,000 次，两种策略的平均实际路程使用同一批共同成功轨迹。"]
    (ROOT/"固定实例全量结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
if __name__=="__main__":main()

