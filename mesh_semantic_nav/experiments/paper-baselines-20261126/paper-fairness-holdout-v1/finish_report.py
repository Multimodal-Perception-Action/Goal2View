"""Assemble the final readout after all independent evidence files exist."""
import json
import tarfile
import time
from pathlib import Path
from compile_results import ROOT,E,cat,ext,fixed,main
required=[fixed/"full-passed.json",ROOT/"paired.csv"]
required.append(ext/"complete-reproducibility-digests.json")
required.extend(cat/(d+"-full.json") for d in ("hssd","mp3d"))
required.extend(ext/(f"{d}-{m}-full-canonical.json") for d in ("hssd","mp3d") for m in ("partnr","mteqa","mteqa224","visibility"))
while not all(p.is_file() and p.stat().st_size for p in required):time.sleep(40)
for ds in ("hssd","mp3d"):
    audited=json.loads((ext/f"{ds}-partnr-full-canonical.json").read_bytes())
    assert audited["candidate_has_qualified"] is not None and audited["historical_spl_keys_matched"]
main()
paths=[ROOT/"整轮实验汇总.md",ROOT/"holdout-frozen.json",ROOT/"paired.csv",ROOT/"holdout-results.json",ROOT/"building-confidence.csv",ROOT/"full-passed.json",ROOT/"pilot-passed.json",
       E/"pool-planner-cross-v1/full-report-zh.md",fixed/"full-summary.csv",fixed/"full-episodes.csv",fixed/"full-pairs.csv",fixed/"full-scenes.csv",
       E/"known-category-factor-v1/PROTOCOL.md",E/"external-expert-stance-v1/PROTOCOL.md"]
for p in (cat,ext):paths.extend(x for x in p.glob("*full*") if x.is_file())
for p in (ROOT/"assets").glob("*/ready.json"):paths.append(p)
tmp=ROOT/"results.tar.gz.part"
with tarfile.open(tmp,"w:gz") as archive:
    for p in paths:archive.add(p,arcname=str(p.relative_to(E)),recursive=False)
tmp.replace(ROOT/"results.tar.gz")
print("VALIDATED",len(paths),"files",flush=True)

