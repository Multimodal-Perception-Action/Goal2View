"""Finish a repeated short-range discrete-action orbit at its closest visited phase."""
from collections import deque
import math


class CycleStop:
    def __init__(self, step_m, turn_rad):
        self.radius = step_m
        self.max_period = 2 * round(2 * math.pi / turn_rad) + 4
        self.history = deque(maxlen=2 * self.max_period + 1)
        self.actions = deque(maxlen=2 * self.max_period)
        self.threshold = None
        self.deadline = -1
        self.latched = False
        self.period = None
        self.tick = -1

    @staticmethod
    def same(a,b):
        return math.dist(a[:3],b[:3]) <= .003 and math.dist(a[3:5],b[3:5]) <= .01

    def observe(self, pose, residual, last_action):
        self.tick += 1
        if last_action is not None:
            self.actions.append(last_action)
        self.history.append((*pose,residual))
        if self.latched:
            return True
        if self.threshold is not None:
            if self.tick > self.deadline:
                self.threshold = None
            elif residual <= self.threshold:
                self.latched = True
                return True
            else:
                return False
        if residual > self.radius or len(self.actions)<4:
            return False
        states, actions = list(self.history), list(self.actions)
        for length in range(2,min(self.max_period,len(actions)//2)+1):
            if actions[-length:] != actions[-2*length:-length]:
                continue
            if any(not self.same(states[-1-i],states[-1-i-length]) for i in range(length+1)):
                continue
            # Commit only within one forward step, after two matching physical laps.
            self.period = length
            self.threshold = min(p[-1] for p in states[-length:]) + .003
            self.deadline = self.tick + length + 1
            if residual <= self.threshold:
                self.latched = True
            return self.latched
        return False

