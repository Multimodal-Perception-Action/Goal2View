#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
. ../official-run/runtime.sh
for pid in $(pgrep -u "$USER" -f '^/usr/bin/python3.12 -u install_locked.py$' || true); do
  if [ "$(readlink -f "/proc/$pid/cwd")" = "$(pwd -P)" ]; then
    kill -TERM "$pid"
    for i in $(seq 30); do
      [ ! -e "/proc/$pid" ] && break
      if grep -q '^State:.*Z' "/proc/$pid/status"; then break; fi
      sleep 0.2
    done
  fi
done
exec /usr/bin/python3.12 -u install_locked.py

