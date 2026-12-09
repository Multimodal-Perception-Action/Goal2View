#!/usr/bin/env bash
set -euo pipefail
base=/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier/torch/hub/checkpoints
mkdir -p "$base"
dst="$base/resnet34-333f7ec4.pth"
if [ ! -f "$dst" ]; then
  curl -fsSL --retry 2 --connect-timeout 10 --max-time 600 https://download.pytorch.org/models/resnet34-333f7ec4.pth -o "$dst.part"
  hash=$(sha256sum "$dst.part")
  [[ "$hash" == 333f7ec4* ]] || exit 1
  mv -n "$dst.part" "$dst"
fi
sha256sum "$dst"
