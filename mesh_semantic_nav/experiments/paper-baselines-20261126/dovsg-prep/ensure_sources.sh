#!/usr/bin/env bash
set -euo pipefail
cd /storage/users/lijingxuan/mesh-semantic-nav/experiments/paper-baselines-20261126/dovsg-prep
source ./dovsg-runtime.sh
while pgrep -u "$(id -u)" -f '^/amax/lijingxuan/glmap-runtime/env/bin/python -u stage_sources.py$' >/dev/null; do sleep 15; done
for attempt in 1 2 3; do
  if /amax/lijingxuan/glmap-runtime/env/bin/python -u stage_sources.py; then exit 0; fi
  sleep 15
done
exit 1
