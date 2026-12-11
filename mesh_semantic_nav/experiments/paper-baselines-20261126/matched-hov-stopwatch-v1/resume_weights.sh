#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for pid in $(pgrep -u "$USER" -f '^/amax/lijingxuan/glmap-runtime/env/bin/python -u weights.py$' || true); do
  if [ "$(readlink -f "/proc/$pid/cwd")" = "$(pwd -P)" ]; then
    kill -TERM "$pid"
    while [ -d "/proc/$pid" ] && ! grep -q '^State:.*Z' "/proc/$pid/status"; do sleep 0.2; done
  fi
done
exec /amax/lijingxuan/glmap-runtime/env/bin/python -u weights.py

