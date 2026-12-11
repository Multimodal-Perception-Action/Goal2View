"""Report only complete, episode-matched method results while the other builders finish."""
import json
from layout import F, WORK

def main():
    for method in ("vlmaps", "conceptgraphs", "ovsg", "clio", "dual"):
        rows = []
        for scene, ids in F["full"].items():
            root = WORK / "runs" / method / scene
            for episode in ids:
                p = root / (episode + ".json")
                if not p.exists():
                    break
                r = json.loads(p.read_bytes())
                assert r["key"] == scene + "/" + episode
                rows.append(r)
            else:
                continue
            break
        if len(rows) == 2195:
            hits = sum(r["success"] for r in rows)
            print(method, hits, hits / len(rows), sum(r["spl"] for r in rows) / len(rows))

if __name__ == "__main__":
    main()

