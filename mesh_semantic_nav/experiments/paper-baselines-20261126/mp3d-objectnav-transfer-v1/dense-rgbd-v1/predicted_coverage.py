"""Count official tasks for which the frozen visual map contains any object of the requested class."""
import csv
import json
from collections import Counter
from layout import PREVIOUS, WORK, HERE

def target_categories(root, method, scene):
    directory = root / "clio-out" / "semantic_maps" if method == "clio" else root / "maps" / method
    entities = json.loads((directory / (scene + ".json")).read_bytes())["entities"]
    return {e["category"] for e in entities}

def main():
    out = HERE / "results"
    with (PREVIOUS / "paired-release" / "episodes.csv").open(encoding="utf-8-sig") as handle:
        tasks = [(r["scene"], r["category"]) for r in csv.DictReader(handle) if r["method"] == "dual"]
    assert len(tasks) == 2195
    counts = Counter(tasks)
    rows = []
    for method in ("vlmaps", "conceptgraphs", "ovsg", "clio"):
        for cond in ("sparse16", "dense"):
            root = WORK if cond == "dense" else PREVIOUS if method == "vlmaps" else PREVIOUS / "aligned-v2"
            n_found = 0
            pairs_found = 0
            for scene in sorted({key[0] for key in counts}):
                present = target_categories(root, method, scene)
                for (s, category), n in counts.items():
                    if s == scene and category in present:
                        n_found += n
                        pairs_found += 1
            rows.append(dict(method=method, condition=cond, episodes=2195, with_predicted_category=n_found,
                             total_scene_category_pairs=len(counts), matched_scene_category_pairs=pairs_found))
    with (out / "predicted-category-coverage.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["method"], row["condition"], row["with_predicted_category"], "of 2195")

if __name__ == "__main__":
    main()

