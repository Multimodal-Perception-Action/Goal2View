#!/usr/bin/env bash
set -u
ROOT=/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier
P=$(dirname "$(realpath "$0")")
cd "$ROOT" || exit 1
# The distribution archive embeds the upstream commit SHA in the PAX global header.
(
 curl -fsSL --retry 2 --connect-timeout 12 --max-time 1800 https://codeload.github.com/cvg/OpenFrontier/tar.gz/refs/heads/main -o source.complete.part &&
 tar -tzf source.complete.part >/dev/null &&
 mv source.complete.part source.complete.tgz &&
 tar -xzf source.complete.tgz &&
 sha256sum source.complete.tgz &&
 head -c 2048 <(gzip -cd source.complete.tgz) | strings | head -10
) >"$P/logs/source.log" 2>&1 &
(
 cd assets || exit 1
 export HTTPS_PROXY=${HTTPS_PROXY:-} HTTP_PROXY=${HTTP_PROXY:-}
 /amax/lijingxuan/glmap-runtime/vlmaps-original-20261109/env/bin/gdown 11SugqEg3LR2voKdLvq9Xe_zch10ek006 -O rgbd_11cls.pth.part &&
 mv rgbd_11cls.pth.part rgbd_11cls.pth && sha256sum rgbd_11cls.pth
) >"$P/logs/unet.log" 2>&1 &
(
 cd assets || exit 1
 curl -fLsS --retry 2 --connect-timeout 10 --max-time 600 https://raw.githubusercontent.com/bdaiinstitute/vlfm/refs/heads/main/data/pointnav_weights.pth -o pointnav_weights.pth.part &&
 mv pointnav_weights.pth.part pointnav_weights.pth && sha256sum pointnav_weights.pth
) >"$P/logs/pointnav.log" 2>&1 &
wait
