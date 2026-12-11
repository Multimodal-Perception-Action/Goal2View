"""Aggregate paired outcomes by building without treating repeated episodes as independent."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

out = Path(__file__).parent / "results"
groups = defaultdict(lambda: defaultdict(list))
with (out / "all-pairs.csv").open() as f:
    for r in csv.DictReader(f):
        groups[(r["protocol"], r["dataset"], r["source"])][r["key"].split("/")[0]].append(
            int(r["on_hit"]) - int(r["off_hit"]))
stats = []
for group, scenes in sorted(groups.items()):
    counts = np.asarray([(len(v),sum(v)) for k,v in sorted(scenes.items())])
    rng = np.random.default_rng(20261128)
    idx = rng.integers(len(counts), size=(10000,len(counts)))
    total = counts[idx].sum(axis=1)
    bounds = np.quantile(100 * total[:,1] / total[:,0], [.025,.975])
    stats.append(dict(protocol=group[0],dataset=group[1],source=group[2],buildings=len(scenes),
                      sr_change_pp=100*counts[:,1].sum()/counts[:,0].sum(),low_pp=bounds[0],high_pp=bounds[1]))
(out/"paired-building-intervals.json").write_text(json.dumps(stats,indent=2))
for r in stats: print(r['protocol'],r['dataset'],r['source'],r['buildings'],*(round(r[k],2) for k in ['sr_change_pp','low_pp','high_pp']))
