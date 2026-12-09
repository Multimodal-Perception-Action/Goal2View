"""Draw the two recorded trajectories and distance histories for HSSD episode 102343992/10."""
import gzip
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

D=Path(__file__).resolve().parents[1]/"example"
def read(name):
    return json.loads(gzip.decompress((D/(name+"-10.json.gz")).read_bytes()))
old=read("diagnosis")["tracks"]
new=read("repair")["methods"]["visibility"]
v, m=old["visibility"],old["mapg"]
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.right":False,"axes.spines.top":False,
                     "axes.unicode_minus":False,"axes.titlelocation":"left","font.size":10})
fig,ax=plt.subplots(1,2,figsize=(11.8,4.7),layout="constrained",gridspec_kw={"width_ratios":[1,1.4]})
blue="#2469a3";orange="#ac5925";green="#0d755b"
origin=np.array(v["positions"][0])[[0,2]]
for r,col,lab in [(m,orange,"MAPG"),(v,blue,"我们的选点")]:
    pts=np.array(r["positions"])[:,[0,2]]-origin
    goal=np.array(r["goal"])[[0,2]]-origin
    ax[0].plot(*pts.T,color=col,lw=1.8,label=lab)
    ax[0].scatter(*goal,marker="*",s=110,color=col,edgecolor="white",linewidth=.6,zorder=5)
ax[0].scatter(0,0,marker="s",color="black",s=19,zorder=5,label="共同起点")
ax[0].scatter([],[],marker="*",color="#555555",s=65,label="各自的选定终点")
ax[0].set(aspect="equal",xlabel="相对起点 X（m）",ylabel="相对起点 Z（m）",title="同一实例，两种选点的实际行走轨迹")
ax[0].legend(loc="center left",bbox_to_anchor=(1.04,.48),frameon=False,fontsize=8)
pos=v["first_eligible_stop_tick"];stop=len(new["actions"])
start=max(0,pos-5);end=min(500,max(stop+12,pos+45))
ix=np.arange(start,end+1)
ax[1].axhspan(0,10,color="#deeee9",alpha=.8)
ax[1].axhline(10,ls="--",lw=1,color="#747d80")
ax[1].step(ix,100*np.array(v["goal_distances_m"])[ix],where="post",color=orange,label="到选定终点",lw=1.8)
ax[1].step(ix,100*np.array(v["ref_distances_m"])[ix],where="post",color=blue,label="到最近官方视点",lw=1.8)
ax[1].scatter(stop,100*new["final"],marker="D",s=43,color=green,zorder=5,label=f"修订版 STOP（第 {stop} 步）")
ax[1].set(xlabel="已执行动作数",ylabel="测地距离（cm）",ylim=(0,32),xlim=(start,end),
          title=f"末段每 {v['final_period']} 步重复，原版持续到第 500 步")
ax[1].xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
ax[1].legend(frameon=True,loc="upper right",fontsize=8)
for a in ax:a.grid(color="#97a6af",alpha=.18)
fig.suptitle("HSSD 102343992/10   |   进入官方 10 cm 范围后为何仍超时",fontsize=15,fontweight="bold")
fig.savefig(D/"停车回放.png",dpi=160)

