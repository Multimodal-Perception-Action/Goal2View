"""Check which annotated elevations actually have support on the frozen navigation mesh."""
import json
import habitat_sim
import numpy as np
from layout import F, HERE, WORK
from pathlib import Path
from survey import support

scene = "Z6MFQCViBuw"
path = Path(F["meshes"][scene]).with_suffix(".navmesh")
finder = habitat_sim.PathFinder()
assert finder.load_nav_mesh(str(path))
points, islands = support(finder)
audit = json.loads((WORK / "frames" / scene / "coverage.json").read_text())
levels = np.asarray(audit["level_z"])
closest = abs(points[:, 1, None] - levels[None, :]).argmin(1)
report = dict(scene=scene, grid_y_range=[float(points[:, 1].min()), float(points[:, 1].max())],
              levels=levels.tolist(), supported_reference_bins=np.bincount(closest, minlength=len(levels)).tolist())
(HERE / "results" / "navmesh-floor-audit.json").write_text(json.dumps(report, indent=2))
print(report)

