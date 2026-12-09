#!/bin/bash
set -euo pipefail
cached=/amax/zejian/dualstance-review-20261201-105-cache
if [ "${DUALSTANCE_PRIVATE_MOUNTS:-0}" != 1 ]; then
  exec unshare --mount --propagation private env DUALSTANCE_PRIVATE_MOUNTS=1 bash "$0" "$@"
fi
mount --bind /amax/lijingxuan/glmap-runtime/env "$cached/runtime/env"
mount -o remount,bind,ro "$cached/runtime/env"
mount --rbind "$cached/runtime" /amax/lijingxuan/glmap-runtime
export PYTHONDONTWRITEBYTECODE=1
exec /amax/lijingxuan/glmap-runtime/env/bin/python "$@"
