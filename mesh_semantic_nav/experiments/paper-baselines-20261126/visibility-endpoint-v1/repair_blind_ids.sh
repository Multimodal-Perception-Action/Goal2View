#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
source "$d/../official-run/runtime.sh"
cd "$d"
for scene in 103997460_171030507 104862396_172226349; do
  while pgrep -u "$(id -u)" -f "^.*python -u .*/evaluate.py blind $scene$" >/dev/null; do sleep 5; done
done
"$PY" - <<'PY'
from pathlib import Path
import json
p=Path("runs/blind")
ids=json.loads(Path("blind/tasks.json").read_bytes())
for s,ks in ids.items():
    rows={x.stem for x in (p/s).glob("*.json")}
    assert rows=={str(i) for i in range(len(ks))} and rows!=set(ks)
archive=Path("runs/blind-local-ordinal-excluded")
assert p.is_dir() and not archive.exists()
p.rename(archive)
PY
"$PY" -u batch.py blind
"$PY" results.py blind
echo BLIND_VERIFIED
