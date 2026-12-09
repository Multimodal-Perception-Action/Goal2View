"""Use view preferences only for planning, retaining the original execution-time acceptance set."""
from quality147 import RevisedNavigator

class SelectionOnly(RevisedNavigator):
    def plan(self,pos):
        previous=self.rejected.copy() if self.first else None
        count=len(self.changes)
        found=super().plan(pos)
        if len(self.changes)>count:
            self.rejected=previous
        return found
