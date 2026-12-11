"""Recompute every positive arrival predicate from original yaw, executed turns and final pose."""
import json
import math
from collections import Counter
from campaign import ROOT,DATA,METHODS,keys,read

def check(full=False):
    catalog=json.loads((ROOT/'terminal-starts.json').read_bytes())
    counts=Counter()
    maximum=0
    for ds in DATA:
        p=catalog[ds]
        for method in METHODS:
            for key in keys(ds,'full' if full else 'pilot'):
                t=read(method,ds,key)
                start,yaw=p['poses'][key]
                assert math.dist(start,t['start'])<.01
                if t['reason']!='method_arrived':continue
                counts[ds+'/'+method]+=1
                goal=t['goal'];point=t['positions'][-1]
                if method=='partnr':
                    distance=math.hypot(point[0]-goal['point'][0],point[2]-goal['point'][2])
                    center=goal['center']
                    expected=math.atan2(center[2]-point[2],center[0]-point[0])
                    assert distance<.200001
                    limit=.45
                else:
                    assert math.dist(point,goal['point'])<.100001
                    expected=goal['yaw']
                    limit=p['step_angle']/2
                if expected is not None:
                    final=yaw+(t['actions'].count(3)-t['actions'].count(2))*p['step_angle']
                    diff=math.atan2(math.sin(final-expected),math.cos(final-expected))
                    maximum=max(maximum,abs(diff))
                    assert abs(diff)<=limit+.0002,(ds,key,method,diff,limit)
    assert len(counts)==len(DATA)*len(METHODS)
    result=dict(method_arrivals=dict(counts),max_abs_angle_rad=maximum)
    dst=ROOT/('terminal-full.json' if full else 'terminal-pilot.json')
    dst.write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':
    import sys
    check('--full' in sys.argv)
