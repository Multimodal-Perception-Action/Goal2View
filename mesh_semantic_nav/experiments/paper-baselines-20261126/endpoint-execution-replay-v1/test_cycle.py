import math
from cycle_stop import CycleStop


def key(x,yaw=0.):
    return (x,0.,0.,math.cos(yaw),math.sin(yaw))


def test():
    guard=CycleStop(.25,math.pi/6)
    for t in range(35):
        assert not guard.observe(key(t*.01),.23,1 if t else None)
    guard=CycleStop(.25,math.pi/6)
    for t in range(20):
        assert not guard.observe(key(t%2),.9,1 if t else None)
    # A repeated two-phase oscillation must finish at the closer phase.
    guard=CycleStop(.25,math.pi/6)
    decisions=[]
    for t in range(7):
        decisions.append(guard.observe(key(.14 if t%2==0 else .11),.14 if t%2==0 else .11,
                                       None if t==0 else (1 if t%2 else 2)))
    assert decisions==[False,False,False,False,False,True,True]
    print("passed progression, distant orbit, and near-orbit latch")


if __name__=="__main__":test()

