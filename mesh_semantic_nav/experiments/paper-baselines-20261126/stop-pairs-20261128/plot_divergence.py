"""Plot displacement after the first counterfactual STOP using stored simulator positions."""
import json
import math
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
out=Path(sys.argv[1])
fig, axs=plt.subplots(2,1,figsize=(3.35,2.07))
fig.subplots_adjust(left=.13,right=.98,top=.91,bottom=.23,hspace=1.16)
for ax,(file,scene,k,color,label) in zip(axs,[('6','102815835',67,'#176359','Rescue'),('15','102344529',20,'#934420','Loss')]):
    rec=json.loads((root/"paired-examples"/(file+'.json')).read_text(encoding="utf8"))
    off,on=rec['select'],rec['both']
    assert off['key']==on['key']==scene+'/'+file
    assert off['actions'][:k]==on['actions'][:k] and off['positions'][:k+1]==on['positions'][:k+1]
    assert off['actions'][k] in ('stop',0) and on['actions'][k] not in ('stop',0)
    pts=on['positions'][k:]
    y=[math.dist(p,pts[0]) for p in pts]
    x=list(range(len(y)))
    ax.plot(x,y,lw=.7,color=color)
    ax.scatter([x[-1]],[y[-1]],s=9,color=color,zorder=4,clip_on=False)
    ax.set_xlim(0,x[-1]);ax.set_ylim(-.015,.415)
    ax.set_xticks([0,x[-1]//2,x[-1]])
    ax.set_yticks([0,.4],['0','.4'])
    ax.tick_params(labelsize=6.6,pad=1.5,length=2,width=.6)
    ax.spines[['right','top']].set_visible(False)
    ax.spines[['left','bottom']].set_linewidth(.6)
    ax.set_title(f"{label}   {scene}/{file}",loc='left',fontsize=7.6,fontweight='bold',pad=1.5)
fig.text(.56,.045,'Actions since the declined STOP',ha='center',fontsize=7.5)
fig.text(.018,.53,'Displacement (m)',rotation=90,ha='center',va='center',fontsize=7.3)
fig.savefig(out)
