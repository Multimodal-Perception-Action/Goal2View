"""Recompute Table I uncertainty from frozen per-episode scores; no policy execution."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED, RESAMPLES = 20261202, 10000
METHODS = ["bim", "hovsg", "ok_robot", "mt_eqa", "partnr", "mapg",
           "ovsegdt_gt_mask", "threediff_mesh_stop", "dualstance"]
SOURCES = ["full-original-episodes.csv", "full-2026-episodes.csv"]

def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

def building(dataset, scene):
    return scene.split("_", 1)[0] if dataset == "hssd" else scene

records = defaultdict(dict)
for source in SOURCES:
    for row in read(source):
        d, m = row["dataset"], row["method"]
        key = row["scene"], row["episode"]
        assert key not in records[d, m], (d, m, key)
        success = int(row["success"])
        spl = float(row["spl"]) if row["spl"] else math.nan
        assert success in (0, 1) and (math.isnan(spl) or 0 <= spl <= 1)
        records[d, m][key] = dict(scene=key[0], episode=key[1],
                                category=row["category"], success=success, spl=spl)

reference = {(r["dataset"], r["method"]): r for r in read("full-summary.csv")}
assert set(records) == set(reference)
summary, clusters, datasets = [], [], {}
for dataset, expected_n, expected_spl_n, expected_buildings in [
        ("hssd", 1248, 1217, 41), ("mp3d", 2195, 2195, 11)]:
    shared = records[dataset, "dualstance"]
    keys = sorted(shared)
    scenes = sorted({key[0] for key in keys})
    names = sorted({building(dataset, s) for s in scenes})
    assert len(keys) == expected_n and len(names) == expected_buildings
    mapping = {s: building(dataset, s) for s in scenes}
    index = {b: i for i, b in enumerate(names)}
    draws = np.random.default_rng(SEED).integers(len(names), size=(RESAMPLES, len(names)))
    datasets[dataset] = dict(scenes=len(scenes), buildings=len(names),
                            scene_to_building=mapping, bootstrap_index_sha256=hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest())
    for method in METHODS:
        rs = records[dataset, method]
        assert sorted(rs) == keys
        # Each block stores the numerator and denominator for each original metric.
        blocks = np.zeros((len(names), 4), dtype=float)
        for key in keys:
            r, ref = rs[key], shared[key]
            assert r["category"] == ref["category"]
            assert math.isfinite(r["spl"]) == math.isfinite(ref["spl"])
            block = blocks[index[building(dataset, r["scene"])]]
            block[0] += r["success"]
            block[1] += 1
            if math.isfinite(r["spl"]):
                block[2] += r["spl"]
                block[3] += 1
        sums = blocks.sum(axis=0)
        assert int(sums[1]) == expected_n and int(sums[3]) == expected_spl_n
        sr, spl = 100 * sums[0] / sums[1], sums[2] / sums[3]
        old = reference[dataset, method]
        assert int(sums[0]) == int(old["success"])
        assert abs(sr - float(old["sr_pct"])) < 1e-10
        assert abs(spl - float(old["spl"])) < 1e-12
        boot = blocks[draws].sum(axis=1)
        assert np.all(boot[:, 1] > 0) and np.all(boot[:, 3] > 0)
        sr_boot, spl_boot = 100 * boot[:, 0] / boot[:, 1], boot[:, 2] / boot[:, 3]
        # Verify block aggregation against explicit duplicated episode samples.
        if method in ("dualstance", "ovsegdt_gt_mask"):
            grouped = {name: [rs[k] for k in keys if building(dataset, k[0]) == name] for name in names}
            for replicate in (0, 49, 9999):
                sampled = [r for i in draws[replicate] for r in grouped[names[i]]]
                finite = [r["spl"] for r in sampled if math.isfinite(r["spl"])]
                assert abs(100 * sum(r["success"] for r in sampled) / len(sampled) - sr_boot[replicate]) < 1e-10
                assert abs(math.fsum(finite) / len(finite) - spl_boot[replicate]) < 1e-12
        sr_ci, spl_ci = np.quantile(sr_boot, [0.025, 0.975]), np.quantile(spl_boot, [0.025, 0.975])
        summary.append(dict(dataset=dataset, method=method, scenes=len(scenes), buildings=len(names),
                            n=int(sums[1]), hits=int(sums[0]), sr_pct=sr, sr_ci_low=float(sr_ci[0]),
                            sr_ci_high=float(sr_ci[1]), sr_bootstrap_se=float(np.std(sr_boot, ddof=1)),
                            sr_bootstrap_variance=float(np.var(sr_boot, ddof=1)),
                            spl_n=int(sums[3]), spl=spl, spl_ci_low=float(spl_ci[0]),
                            spl_ci_high=float(spl_ci[1]), spl_bootstrap_se=float(np.std(spl_boot, ddof=1)),
                            spl_bootstrap_variance=float(np.var(spl_boot, ddof=1))))
        for name, block in zip(names, blocks):
            clusters.append(dict(dataset=dataset, method=method, building=name,
                                 n=int(block[1]), hits=int(block[0]),
                                 spl_n=int(block[3]), spl_sum=float(block[2])))
        print(f"{dataset:4s} {method:20s} SR {sr:.2f} [{sr_ci[0]:.2f}, {sr_ci[1]:.2f}] "
              f"SPL {spl:.4f} [{spl_ci[0]:.4f}, {spl_ci[1]:.4f}]")

def write_csv(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

write_csv("table1-uncertainty.csv", summary)
write_csv("table1-building-totals.csv", clusters)
report = dict(status="verified", resamples=RESAMPLES, rng_seed=SEED, numpy_version=np.__version__,
              interval="Two-sided percentile interval: 2.5th and 97.5th percentiles, linear quantiles.",
              sampling="Resample B base-building clusters uniformly with replacement, retaining every episode within each selected cluster; use the same draws for all methods in a dataset.",
              estimator="Ratio of pooled metric sums to pooled valid episode counts; not an unweighted average of building means.",
              missing_spl="The same 31 nonfinite-distance HSSD episodes stay in SR and are excluded from SPL for every method.",
              cluster_rule="HSSD scene ID before the first underscore, matching the additional-building exclusion rule; full MP3D scene ID.",
              interpretation="Descriptive uncertainty over sampled evaluation buildings with fixed policies and episode lists. Not standard deviation across independent runs or a guarantee for unobserved buildings.",
              multiplicity="Marginal intervals per metric and method; no familywise coverage or significance ranking from overlap.",
              finite_sample_limit="MP3D contains only 11 building clusters; interpret its bootstrap intervals descriptively.",
              sources={name: digest(ROOT / name) for name in SOURCES + ["full-summary.csv", "additional-hssd-protocol.json"]},
              source_hash_encoding="SHA-256 of file bytes with CRLF normalized to LF.",
              script_sha256=digest(Path(__file__)), datasets=datasets, results=summary)
(ROOT / "table1-uncertainty.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
