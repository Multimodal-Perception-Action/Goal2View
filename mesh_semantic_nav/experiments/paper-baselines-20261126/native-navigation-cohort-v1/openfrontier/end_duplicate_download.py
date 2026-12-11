"""End just the branch's redundant large archive transfer after verifying the pinned Python tree."""
import os,signal
from pathlib import Path
here=Path(__file__).resolve().parent
lines=(here/"logs/sam3-python.log").read_text()
if "5dd401d1c5c1d5c3eedff06d41b77af824517619 verified 196 files" not in lines: raise RuntimeError("No verified source")
for root in Path("/proc").iterdir():
    if not root.name.isdecimal(): continue
    try:
        args=(root/"cmdline").read_bytes().split(bytes([0]))
        if args[:2] != [b"bash",b"stage_sam3_source.sh"] or (root/"cwd").resolve()!=here:
            continue
        for pid in (root/"task"/root.name/"children").read_text().split():
            child=Path("/proc")/pid
            ca=(child/"cmdline").read_bytes().split(bytes([0]))
            if ca[0] == b"curl" and b"https://codeload.github.com/facebookresearch/sam3/tar.gz/5dd401d1c5c1d5c3eedff06d41b77af824517619" in ca:
                os.kill(int(pid),signal.SIGTERM)
                print("Ended duplicate source transfer",pid)
    except (FileNotFoundError,PermissionError,ProcessLookupError):
        continue
