"""Render recorded PHYSICS positions on the map; explicitly not a camera capture."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from matplotlib.patches import Circle,Rectangle
from mesh_semantic_nav.bundle import MapBundle
from mesh_semantic_nav.types import RobotProfile
from mesh_semantic_nav.geometry import build_grid
p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--profile',required=True)
p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args()
run=Path(a.run);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
if out.exists():raise FileExistsError(out)
config=json.loads((run/'config.json').read_text());records=json.loads((run/'physical_trajectory.json').read_text())
profile=RobotProfile(**json.loads(Path(a.profile).read_text()));grid=build_grid(MapBundle.load(a.bundle),config.get('floor','0'),profile,.05)
t=np.array([r['time'] for r in records]);xy=np.array([r['xyz'][:2] for r in records]);h,w=grid.free.shape
fig,ax=plt.subplots(figsize=(7,6),dpi=110);extent=[grid.origin[0],grid.origin[0]+w*grid.resolution,grid.origin[1],grid.origin[1]+h*grid.resolution]
ax.imshow(grid.free,cmap='gray',origin='lower',extent=extent,vmin=0,vmax=1)
line,=ax.plot([],[],color='#008c83',lw=2);robot=Circle(xy[0],profile.radius,fc='#00a79d',ec='black');ax.add_patch(robot)
ax.scatter(*xy[0],marker='s',c='#007bff',s=55,label='Actual start')
if 'goal' in config:ax.scatter(*config['goal'],marker='*',c='#ff9a00',s=120,label='Coordinate goal')
if config.get('gold_intent'):
    from mesh_semantic_nav.regions import RegionCompiler
    from mesh_semantic_nav.language import intent_from_record
    bundle=MapBundle.load(a.bundle)
    region=RegionCompiler(bundle,profile).compile(intent_from_record(config['gold_intent'],bundle),grid,grid.cell(config['start']))
    rr,cc=np.where(region.standable)
    ax.scatter(grid.origin[0]+(cc+.5)*grid.resolution,grid.origin[1]+(rr+.5)*grid.resolution,s=3,c='#f0b747',alpha=.25,label='Predicted static goal area')
ax.set_aspect('equal');ax.set_xlabel('World X / m');ax.set_ylabel('World Y / m');ax.legend(loc='upper left',fontsize=8)
title=ax.set_title('Recorded physics trajectory / top view',fontsize=12)
fig.text(.5,.015,'Offline replay of measured positions; not a rendered sensor camera.',ha='center',fontsize=8)
events=config.get('events',[]);patches={}
with imageio.get_writer(str(out),fps=12,codec='libx264',quality=7) as video:
    for now in np.arange(t[0],t[-1]+.2,.2):
        i=min(np.searchsorted(t,now),len(t)-1);line.set_data(xy[:i+1,0],xy[:i+1,1]);robot.center=xy[i]
        visible={}
        for event in events:
            if event['time']<=now:visible[event['id']]=event
        for ident,event in visible.items():
            if ident in patches:patches[ident].remove();del patches[ident]
            if event['action']!='remove':
                x,y=event['position'][:2];sx,sy=event['size'][:2]
                patch=Rectangle((x-sx/2,y-sy/2),sx,sy,fc='#c65c28');ax.add_patch(patch);patches[ident]=patch
        title.set_text(f'Recorded physics trajectory / {now:.1f} s')
        fig.canvas.draw();frame=np.asarray(fig.canvas.buffer_rgba())[...,:3].copy();video.append_data(frame)
    fig.savefig(out.with_suffix('.png'),dpi=150)
plt.close(fig);print(str(out))
