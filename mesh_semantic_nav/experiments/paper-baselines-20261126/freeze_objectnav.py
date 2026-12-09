"""Freeze policy inputs and episode IDs independently of scores. Keep scoring references separate."""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stable_order(scene, episode=""):
    return digest(("paper-baselines-20261126/" + scene + "/" + episode).encode())


def save(path, data):
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Frozen file differs: " + str(path))
    if not path.exists():
        path.write_bytes(data)
    return digest(data)


def freeze(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    tasks = []
    ref = []
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    with zipfile.ZipFile(archive) as z:
        files = sorted(n for n in z.namelist() if n.startswith("val/content/") and n.endswith(".json.gz"))
        for filename in files:
            scene = Path(filename).name[:-len(".json.gz")]
            content = json.loads(gzip.decompress(z.read(filename)))
            for ep in content["episodes"]:
                eid = ep["episode_id"]
                cat = ep["object_category"]
                key = f"{scene}/{eid}"
                assert ep["scene_id"] == scene and len(ep["start_position"]) == 3 and len(ep["start_rotation"]) == 4
                assert content["goals_by_category"][f"{scene}_{cat}"]
                tasks.append(dict(key=key, scene=scene, episode=eid, category=cat,
                                  start_position=ep["start_position"], start_rotation=ep["start_rotation"]))
                ref.append(dict(key=key, zip_member=filename, episode_id=eid, goal_key=f"{scene}_{cat}"))
                groups[scene][cat].append(eid)
    assert len(tasks)==len(set(r["key"] for r in tasks))==1248 and len(groups)==42
    categories=sorted({r["category"] for r in tasks})
    eligible=sorted((scene for scene in groups if sorted(groups[scene])==categories), key=stable_order)
    if len(eligible)<2:
        raise ValueError("Need two scenes covering every published category")
    smoke=[]
    for scene in eligible[:2]:
        for category in categories:
            eid=min(groups[scene][category],key=lambda e:stable_order(scene,e))
            smoke.append(f"{scene}/{eid}")
    assert len(categories)==6 and len(set(smoke))==12
    def lines(rows):
        return b"".join((json.dumps(r,separators=(",",":"),sort_keys=True)+"\n").encode() for r in rows)
    files={
        "policy-inputs.jsonl":lines(tasks),
        "scorer-locations.jsonl":lines(ref),
        "smoke-ids.txt":("\n".join(smoke)+"\n").encode(),
    }
    frozen={k:save(output/k,v) for k,v in files.items()}
    stats=dict(episodes=len(tasks), scenes=len(groups), categories=categories, smoke_scenes=eligible[:2],
               smoke_count=len(smoke),source_zip_sha256=digest(archive.read_bytes()),files_sha256=frozen)
    save(output/"freeze.json",(json.dumps(stats,indent=2)+"\n").encode())
    print(json.dumps(stats))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    freeze(args.archive,args.output)
