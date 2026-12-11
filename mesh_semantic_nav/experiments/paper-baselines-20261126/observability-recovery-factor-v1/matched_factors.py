"""Matched follower exposure for the observability x recovery intervention."""
from nav3d import Navigator
from station_policy import SupportedNavigator


class MatchedNavigator(SupportedNavigator):
    def __init__(self, sim, surface, category, select, recover):
        # All arms evaluate the same trigger on the original candidate pool.
        super().__init__(sim, surface, category, use_views=True)
        self.select = select
        self.recover = recover
        self.eligibility = None

    def plan(self, pos):
        first = self.initial_plan
        trace_start = len(self.trace)
        ok = super().plan(pos)
        if not first or not ok:
            return ok
        self.eligibility = bool(self.chasing)
        if self.select or not self.chasing:
            return True
        # The frozen policy accepted a switch. Keep the precise follower active,
        # but restore the original shortest-path endpoint for the unranked arm.
        original = self.trace[trace_start]
        switch = self.events.pop()
        assert switch['kind'] == 'view_switch'
        del self.trace[trace_start:]
        assert Navigator.plan(self, pos)
        selected = self.trace[-1]
        assert (selected['endpoint'], selected['object_id']) == (original['endpoint'], original['object_id'])
        self.events.append(dict(kind='matched_approach', object_id=selected['object_id']))
        return True

    def alternative(self, pos):
        if not self.recover:
            return False
        return super().alternative(pos)

    def act(self):
        if self.recover:
            return super().act()
        pos, yaw = self.pose()
        self.steps += 1
        if self.chasing:
            return self.follow(pos, yaw)
        action = Navigator.act(self)
        if self.chasing:
            self.last_forward = None
            return self.follow(pos, yaw)
        return action
