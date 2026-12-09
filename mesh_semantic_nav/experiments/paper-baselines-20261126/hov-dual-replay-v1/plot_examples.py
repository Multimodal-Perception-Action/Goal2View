"""Plot actual archived paths in metres relative to the common episode start."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from audit import OUT, paths

def main():
    fig,axes=plt.subplots(1,2,figsize=(11,5.8))
    colors={"dual":"#007569","hov":"#d36b1f"}
    styles={"dual":"-","hov":"--"}
    for ax,key,label in zip(axes,["102344529/12","102344529/25"],
                             ["Different planned stops, same instance","Same first endpoint, different outcomes"]):
        info=json.loads((OUT/"cases"/(key+".json")).read_bytes())
        native=info["original"]
        ps={m:np.asarray(json.loads(p.read_bytes())["positions"])[:,[0,2]] for m,p in paths(key).items()}
        start=ps["dual"][0].copy()
        for m in ps:
            p=ps[m]-start
            ax.plot(*p.T,color=colors[m],ls=styles[m],lw=2,alpha=.84)
            ax.scatter(*p[-1],marker="s" if m=="dual" else "x",s=77,facecolors="none" if m=="dual" else colors[m],
                       edgecolors=colors[m],linewidths=2,zorder=5)
        ax.scatter(0,0,marker="*",color="#173653",s=125,zorder=6)
        ax.set_aspect("equal",adjustable="datalim")
        ax.set_xlabel("x from start (m)")
        ax.set_ylabel("z from start (m)")
        ax.grid(True,alpha=.2)
        ax.set_title(label+"\n"+key,loc="left",fontsize=11)
        tag="Final distance to an official viewpoint"
        txt="Dual map %.3f m   |   HOV-SG %.3f m"%(native["dual"]["final"],native["hov"]["final"])
        ax.text(.5,-.18,tag+"\n"+txt,ha="center",va="top",transform=ax.transAxes,fontsize=10)
    fig.suptitle("Two HSSD episodes replayed from the original action logs",fontsize=16,fontweight="bold",x=.05,ha="left")
    fig.legend([Line2D([0],[0],marker="*",lw=0,color="#173653",ms=10),
                Line2D([0],[0],marker="s",color=colors["dual"],markerfacecolor="none",lw=2),
                Line2D([0],[0],marker="x",ls="--",color=colors["hov"],lw=2)],
               ["Start","Dual map: path and actual stop","HOV-SG adapter: path and actual stop"],
               loc="upper left",bbox_to_anchor=(.05,.925),frameon=False,ncol=3)
    fig.subplots_adjust(top=.76,bottom=.2,wspace=.33,left=.08,right=.97)
    fig.savefig(OUT/"replayed_paths.png",dpi=150)
    plt.close(fig)
if __name__=="__main__":main()
