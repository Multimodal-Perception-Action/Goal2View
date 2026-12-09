"""Bridge public ObjectNav category names to the publisher's vocabulary, without scene truth."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def resolve_goal(vocab, category, dataset):
    label = category.replace("_", " ")
    goal = {"potted plant": "plant"}.get(label, label)
    terms = {goal}
    if dataset == "mp3d" and category in {"tv_monitor", "seating"}:
        # Category-index table from the dataset publisher. Only words explicitly
        # classified in this public taxonomy may be mapped to an author class.
        with (HERE / "category_mapping.tsv").open(encoding="utf-8-sig") as stream:
            rows = csv.DictReader(stream, delimiter="\t")
            terms.update(s.strip().lower().replace("_", " ") for r in rows
                         if r["mpcat40"] == category
                         for s in (r["raw_category"], r["category"]) if s.strip())
    canonical = []
    if goal in vocab.categories:
        canonical = [goal]
    else:
        for i, name in enumerate(vocab.categories):
            if name in terms or terms.intersection(vocab.member_pools[i]):
                canonical.append(name)
    if not canonical:
        raise ValueError(("Unsupported public category", category, sorted(terms)))
    if len(canonical) > 1 and category not in {"tv_monitor", "seating"}:
        raise ValueError(("Ambiguous publisher category", category, canonical))
    ids = frozenset(j for name in canonical for j in vocab.accepted_class_ids(vocab.categories.index(name)))
    return goal, "|".join(canonical), ids

