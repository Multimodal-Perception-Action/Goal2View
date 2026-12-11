"""Summarize observed artifacts in this run; policy scores require actual scored terminals."""
from pathlib import Path
import hashlib,json,os,platform,datetime
here=Path(__file__).resolve().parent
w=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier")
load=lambda p:json.loads(p.read_bytes()) if p.is_file() else {}
front=load(here/"frontiernet-sensor-check.json")
wave=load(here/"wavemap-sensor-check.json")
point=load(here/"pointnav-sensor-check.json")
sources=load(here/"runtime-audit.json")
model=w/"OpenFrontier-main/OpenGVLab/InternVL3-2B"
weights=model/"model.safetensors"
partial=model/"model.safetensors.part"
meta=load(here/"internvl-public-manifest.json")
expected=next(x for x in meta["siblings"] if x["rfilename"]=="model.safetensors")
parts=w/"src/internvl-public-chunks"
layout=load(parts/"bounds.json"); chunks = sum(f.stat().st_size for f in parts.glob("*") if f.name.isdecimal())
summary=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(), author_code=sources["upstream_pax"]["comment"],
    package_import=sources["packages"]["nav.pointnav_agent"]["success"],
    weights=sources["weights"], official_sam3_submodule=load(here/"sam3-submodule.json")["sha"],
    sam3_source_verification=(here/"logs/sam3-python.log").read_text().strip(), datasets={},
    policy_only_checks={"frontiernet":front.get("records",[]),"wavemap":wave.get("records",[]),"pointnav":point.get("records",[])},
    internvl=dict(repo=meta["modelId"],revision=meta["sha"],expected_bytes=expected["size"],
                  verified_snapshot=(model/"frozen-revision.json").is_file(),
                  finished_shard_bytes=weights.stat().st_size if weights.is_file() else 0,
                  partial_sequential_bytes=partial.stat().st_size if partial.is_file() else 0,
                  usable_prefix_bytes=layout.get("start",0),finished_range_bytes=chunks),
    blocked_reason="Local segmentation needs authorized facebook/sam3 weights. Searched task owner's storage and first-party Hugging Face cache. The official checkpoint returned HTTP 401; the local Hugging Face OAuth session reported that it had expired. No raw image upload was attempted. Only a model path or renewed access through the HF client is needed.",
    policy_input="category + RGBD + camera pose, simulator bounds in upstream implementation",
    eval_protocol="Habitat-Sim 0.2.5, STOP + viewpoint geodesic < 0.1 m, max 500; upstream MP3D script uses 1.0 m")
for data in ("mp3d","hssd"):
    pre=load(here/"sensor-scorer-preflight"/(data+".json"))
    finished=[]
    for path in (here/"native-results"/data/"pilot").glob("*/*.json"):
        row=load(path)
        if row.get("run_state")=="completed": finished.append(row["key"])
    summary["datasets"][data]=dict(frozen_pilot=pre["pilot"],frozen_full=pre["full"],sensors_validated=len(pre["records"]),
                                   policy_pilot_completed=len(finished), SR=None, SPL=None)
(here/"openfrontier-status.json").write_text(json.dumps(summary,indent=2))
