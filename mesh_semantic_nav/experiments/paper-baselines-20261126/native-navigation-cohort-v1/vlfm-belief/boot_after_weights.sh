#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
N=/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/vlfm-belief
exec 9>"$D/itm-launch.lock"
flock -n 9
while [ ! -f "$N/weights/blip2_pretrained.pth" ] || [ ! -f "$N/weights/eva_vit_g.pth" ]; do sleep 30; done
export NATIVE_DEVICE=3 VLFM_ITM_SERVICE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec bash "$D/lane.sh" VLFM -m vlfm.vlm.blip2itm --port 36272
