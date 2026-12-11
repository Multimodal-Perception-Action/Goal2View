"""Produce one final coverage record only after every frozen scene has a materialized native view."""
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from full_materialize import BASE,DST,E,put_json,verify

def main():
    config=BASE/"assets-manifest.json"
    manifest=json.loads(config.read_bytes())
    extra=BASE/"supplemental-objects.json"
    rows=manifest["files"]+json.loads(extra.read_bytes())
    assert len(rows)==len({r["path"] for r in rows})
    ready={}
    for scene in manifest["scene_ids"]:
        mark=BASE/"ready"/(scene+".json")
        if mark.exists():
            record=json.loads(mark.read_bytes())
            assert record["all_hashes_verified"] and record["scene"]==scene
            assert record["manifest_sha256"]==hashlib.sha256(config.read_bytes()).hexdigest()
            ready[scene]=record
    if len(ready)!=len(manifest["scene_ids"]):raise RuntimeError(("waiting for initial scene materialization",len(ready)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        ok=list(pool.map(lambda r:verify(DST/r["path"],r),rows))
    bad=[r["path"] for r,passed in zip(rows,ok) if not passed]
    if bad:raise ValueError(("post-transfer digest mismatch",bad))
    maps=json.loads((E/"dual_map/full_semantic_maps_v1/map-audit.json").read_bytes())
    assert set(ready)==set(maps["verified"]) and not maps["errors"]
    missing=[(scene,path) for scene,record in ready.items() for path in record.get("unpublished_manipulation_only",[])]
    sidecars={}
    for record in ready.values():
        for path,size in record["other_files"].items():
            if path in sidecars and sidecars[path]!=size:raise ValueError(("conflicting scene sidecar",path))
            sidecars[path]=size
    report=dict(revision=manifest["revision"],scenes=len(ready),templates=manifest["templates"],
        native_object_files=len(rows),native_object_bytes=sum(r["bytes"] for r in rows),
        all_native_object_hashes_verified=True,semantic_maps=len(maps["verified"]),
        navigation_entities=sum(v["entities"] for v in maps["verified"].values()),
        unique_scene_stage_and_shared_metadata_files=len(sidecars),scene_stage_and_shared_metadata_bytes=sum(sidecars.values()),
        unique_native_asset_bytes_including_scene_stage_and_metadata=sum(r["bytes"] for r in rows)+sum(sidecars.values()),
        unpublished_manipulation_references=missing,
        manifest_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        supplement_sha256=hashlib.sha256(extra.read_bytes()).hexdigest())
    put_json(BASE/"release-audit-complete.json",report);print(json.dumps(report),flush=True)
if __name__=="__main__":main()
