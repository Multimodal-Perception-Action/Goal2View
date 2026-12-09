#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p habitat-web/weights
fetch(){
  local url=$1 dest=$2
  if [[ ! -s "$dest" ]];then curl -fL --retry 2 --connect-timeout 12 --max-time 1800 -C - "$url" -o "$dest.part" && mv "$dest.part" "$dest"; fi
}
base=https://habitat-on-web.s3.amazonaws.com/release/checkpoints
fetch "$base/objectnav/objectnav_semseg.ckpt" habitat-web/weights/objectnav_semseg.ckpt & a=$!
fetch "$base/rednet/rednet_semmap_mp3d_tuned.pth" habitat-web/weights/rednet_semmap_mp3d_tuned.pth & b=$!
fetch "$base/depth_encoder/gibson-2plus-resnet50.pth" habitat-web/weights/gibson-2plus-resnet50.pth & c=$!
fetch https://codeload.github.com/Ram81/habitat-imitation-baselines/tar.gz/refs/heads/master habitat-web/source.tar.gz & d=$!
wait "$a"; wait "$b"; wait "$c"; wait "$d"
sha256sum habitat-web/weights/* habitat-web/source.tar.gz >habitat-web/hashes.txt

