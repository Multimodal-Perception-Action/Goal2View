#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
P=$(cd "$D/../.." && pwd)
source "$P/official-run/runtime.sh"
N="$R/native-navigation-cohort-v1/vlfm-belief"
V="$N/sources/VLFM"
link_data() { if [ ! -e "$2" ] && [ ! -L "$2" ]; then ln -s "$1" "$2"; fi; test "$(readlink -f "$2")" = "$(readlink -f "$1")"; }
link_data "$N/sources/yolov7-snapshot" "$V/yolov7"
link_data "$N/sources/GroundingDINO" "$V/GroundingDINO"
link_data "$N/weights/groundingdino_swint_ogc.pth" "$V/data/groundingdino_swint_ogc.pth"
link_data "$N/weights/yolov7-e6e.pt" "$V/data/yolov7-e6e.pt"
link_data "$R/MobileSAM/weights/mobile_sam.pt" "$V/data/mobile_sam.pt"
link_data "$R/dovsg-hssd-20261126/bert-base-uncased" "$V/bert-base-uncased"
mkdir -p "$N/torch/hub/checkpoints"
for f in eva_vit_g.pth blip2_pretrained.pth; do link_data "$N/weights/$f" "$N/torch/hub/checkpoints/$f"; done
