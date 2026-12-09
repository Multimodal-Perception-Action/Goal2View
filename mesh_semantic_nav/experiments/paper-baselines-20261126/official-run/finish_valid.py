"""Evaluate the remaining well-defined episodes of a scene with a pre-action geodesic audit."""
import json
import os
from pathlib import Path
import paired_eval


def main():
    original_reader = paired_eval.read_episodes
    def audited_reader(root, release, args):
        if args.split != "full":
            raise ValueError("Only full runs may use a pre-action coverage audit")
        ds, config = original_reader(root, release, args)
        folder=root/"official-run/input-audit"/args.scene
        rows=json.loads((folder/"benchmark-static.json").read_bytes())
        ids={r["id"] for r in rows}
        if len(rows)!=len(ids) or ids!={ep.episode_id for ep in ds.episodes}:
            raise ValueError("Input audit must cover the complete original scene")
        invalid=[r["id"] for r in rows if r["runtime"] is None or r["runtime"]<=0]
        (folder/"excluded-from-finite-SPL.json").write_text(json.dumps({
            "scene":args.scene,"reason":"Nonfinite or zero pre-action shortest path on native static-object NavMesh",
            "original_count":len(rows),"affected_episode_ids":invalid,
            "accounting":"Retained in the full task manifest; no numerical SPL imputed."
        },indent=2))
        ds.episodes=[ep for ep in ds.episodes if ep.episode_id not in invalid]
        return ds,config
    paired_eval.read_episodes=audited_reader
    paired_eval.main()


if __name__=="__main__":
    main()
